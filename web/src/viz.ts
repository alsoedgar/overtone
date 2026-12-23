import { clamp, midiName } from './api';
import type { DominantFreq } from './types';

function readCssVar(el: Element, name: string, fallback: string): string {
  if (typeof getComputedStyle !== 'function') return fallback;
  const val = getComputedStyle(el).getPropertyValue(name).trim();
  return val || fallback;
}

function parseColorRgb(color: string, fallback: [number, number, number]): [number, number, number] {
  const c = color.trim();
  if (c.startsWith('#')) {
    const clean = c.slice(1);
    const full =
      clean.length === 3
        ? `${clean[0]}${clean[0]}${clean[1]}${clean[1]}${clean[2]}${clean[2]}`
        : clean;
    if (full.length === 6) {
      const n = parseInt(full, 16);
      if (Number.isFinite(n)) return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
  }
  const m = c.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i);
  if (m) {
    return [
      clamp(Math.round(Number(m[1])), 0, 255),
      clamp(Math.round(Number(m[2])), 0, 255),
      clamp(Math.round(Number(m[3])), 0, 255),
    ];
  }
  return fallback;
}

function rgbaStr(color: string, alpha: number, fallback: [number, number, number]): string {
  const [r, g, b] = parseColorRgb(color, fallback);
  return `rgba(${r},${g},${b},${clamp(alpha, 0, 1).toFixed(3)})`;
}

function thermalColor(norm: number): string {
  const ramp = [
    [23, 20, 26],
    [60, 42, 74],
    [138, 86, 114],
    [222, 131, 88],
    [248, 232, 186],
  ];
  const index = clamp(norm, 0, 1) * (ramp.length - 1);
  const i = Math.min(Math.floor(index), ramp.length - 2);
  const rgb = ramp[i].map((v, j) => Math.round(v + (index - i) * (ramp[i + 1][j] - v)));
  return 'rgb(' + rgb.join(',') + ')';
}

// The overview uses the full track, independently of the live oscilloscope.
export class TrackWaveform {
  private peaks: number[] = [];

  constructor(private readonly canvas: HTMLCanvasElement) {
    new ResizeObserver(() => this.paint()).observe(canvas);
  }

  setPeaks(peaks: number[]): void {
    this.peaks = peaks;
    this.paint();
  }

  private paint(): void {
    const { canvas, peaks } = this;
    const ctx = canvas.getContext('2d');
    if (!ctx || !canvas.clientWidth) return;
    const ratio = Math.min(2, devicePixelRatio || 1);
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (!peaks.length) return;
    const bars = Math.max(1, Math.floor(w / 3));
    let max = 0.01;
    for (let i = 0; i < peaks.length; i++) {
      const v = peaks[i];
      if (v > max) max = v;
    }
    const barColor = readCssVar(
      canvas,
      '--stem-guitar',
      readCssVar(canvas, '--text-secondary', '#9c8f81'),
    );
    ctx.fillStyle = rgbaStr(barColor, 0.72, [156, 143, 129]);
    for (let i = 0; i < bars; i++) {
      const from = Math.floor((i * peaks.length) / bars);
      const to = Math.ceil(((i + 1) * peaks.length) / bars);
      let peak = 0;
      for (let j = from; j < to; j++) {
        if (peaks[j] > peak) peak = peaks[j];
      }
      const size = Math.max(2, ((h - 4) * peak) / max);
      ctx.fillRect((i * w) / bars, (h - size) / 2, 1.7, size);
    }
  }
}

const kPitchGuides: Array<{ hz: number; label: string }> = [
  { hz: 82.41, label: 'E2' },
  { hz: 110.0, label: 'A2' },
  { hz: 146.83, label: 'D3' },
  { hz: 196.0, label: 'G3' },
  { hz: 246.94, label: 'B3' },
  { hz: 329.63, label: 'E4' },
  { hz: 440.0, label: 'A4' },
  { hz: 659.25, label: 'E5' },
  { hz: 2000, label: '2k' },
  { hz: 6000, label: '6k' },
];

const kMinHz = 40;
const kMaxHz = 8000;
const kWaterfallPxPerSec = 72;

interface ScopeTheme {
  bg: string;
  vocals: string;
  bass: string;
  guitar: string;
  paper: string;
  muted: string;
  fontMono: string;
}

export class StudioVisualizer {
  private readonly wfCanvas: HTMLCanvasElement;
  private readonly oscCanvas: HTMLCanvasElement;
  private readonly wfBack: HTMLCanvasElement;
  private smoothFft: Float32Array = new Float32Array(0);
  private peakFft: Float32Array = new Float32Array(0);
  private smoothPeaks: Float32Array = new Float32Array(0);
  private lastFreqs: DominantFreq[] = [];
  private wfHasData = false;
  private showHistory = false;
  private maxHz = kMaxHz;
  private pointerX: number | null = null;
  private oscHasData = false;
  private lastFrameMs = 0;
  private lastScrollMs = 0;
  private scrollAccum = 0;
  private theme: ScopeTheme;

  constructor(wfCanvas: HTMLCanvasElement, oscCanvas: HTMLCanvasElement) {
    this.wfCanvas = wfCanvas;
    this.oscCanvas = oscCanvas;
    this.theme = this.readTheme();
    wfCanvas.addEventListener('pointermove', (event) => {
      this.pointerX = event.offsetX;
      this.paintWaterfall();
    });
    wfCanvas.addEventListener('pointerleave', () => {
      this.pointerX = null;
      this.paintWaterfall();
    });
    this.wfBack = document.createElement('canvas');
    this.ensureBackSize();
    this.clearBack();
  }

  private readTheme(): ScopeTheme {
    const el = this.wfCanvas;
    return {
      bg: readCssVar(el, '--scope-bg', '#17141a'),
      vocals: readCssVar(el, '--stem-vocals', '#6ee8ca'),
      bass: readCssVar(el, '--stem-bass', '#ac94ff'),
      guitar: readCssVar(el, '--stem-guitar', '#f7b878'),
      paper: readCssVar(el, '--paper', '#f4eee1'),
      muted: readCssVar(el, '--text-muted', '#a39990'),
      fontMono: readCssVar(el, '--font-mono', 'ui-monospace, Consolas, monospace'),
    };
  }

  private ensureBackSize(): void {
    const rect = this.wfCanvas.getBoundingClientRect();
    const w = Math.max(120, Math.round(rect.width || this.wfCanvas.clientWidth || 640));
    const h = Math.max(60, Math.round(rect.height || this.wfCanvas.clientHeight || 200));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const overlayW = Math.min(180, Math.round(w * 0.24));
    const scrollW = Math.max(80, w - overlayW);
    const targetW = Math.round(scrollW * dpr);
    const targetH = Math.round(h * dpr);
    if (this.wfBack.width === targetW && this.wfBack.height === targetH) return;

    const oldW = this.wfBack.width;
    const oldH = this.wfBack.height;
    let saved: HTMLCanvasElement | null = null;
    if (this.wfHasData && oldW > 0 && oldH > 0) {
      saved = document.createElement('canvas');
      saved.width = oldW;
      saved.height = oldH;
      saved.getContext('2d')?.drawImage(this.wfBack, 0, 0);
    }
    this.wfBack.width = targetW;
    this.wfBack.height = targetH;
    this.clearBack();
    if (saved) {
      const bCtx = this.wfBack.getContext('2d');
      bCtx?.drawImage(saved, 0, 0, oldW, oldH, 0, 0, targetW, targetH);
    }
  }

  private clearBack(): void {
    const ctx = this.wfBack.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = this.theme.bg;
    ctx.fillRect(0, 0, this.wfBack.width, this.wfBack.height);
  }

  private sizeDisplay(canvas: HTMLCanvasElement): {
    ctx: CanvasRenderingContext2D;
    w: number;
    h: number;
  } | null {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(120, Math.round(rect.width || canvas.clientWidth || 640));
    const h = Math.max(60, Math.round(rect.height || canvas.clientHeight || 160));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const pw = Math.round(w * dpr);
    const ph = Math.round(h * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  clear(): void {
    this.theme = this.readTheme();
    this.smoothFft = new Float32Array(0);
    this.peakFft = new Float32Array(0);
    this.smoothPeaks = new Float32Array(0);
    this.lastFreqs = [];
    this.wfHasData = false;
    this.oscHasData = false;
    this.lastFrameMs = 0;
    this.lastScrollMs = 0;
    this.scrollAccum = 0;
    this.clearBack();
    this.paintWaterfall();
    this.paintWaveform();
  }

  pushSpectrum(
    fftDb: number[] | undefined,
    dominantFreqs?: DominantFreq[],
    maxHz = kMaxHz,
  ): void {
    this.theme = this.readTheme();
    this.maxHz = maxHz > kMinHz ? maxHz : kMaxHz;
    this.lastFreqs = dominantFreqs ?? [];
    if (!fftDb?.length) return;
    const now = performance.now();
    const n = fftDb.length;

    if (this.smoothFft.length !== n) {
      this.smoothFft = new Float32Array(n);
      this.peakFft = new Float32Array(n);
      this.lastFrameMs = now;
      this.lastScrollMs = now;
      for (let i = 0; i < n; i++) {
        const val = clamp((fftDb[i] + 96) / 96, 0, 1);
        this.smoothFft[i] = val;
        this.peakFft[i] = val;
      }
    } else {
      const dt =
        this.lastFrameMs > 0
          ? Math.min(0.1, Math.max(0.01, (now - this.lastFrameMs) / 1000))
          : 0.016;
      this.lastFrameMs = now;
      const decay = 0.28 * dt;
      for (let i = 0; i < n; i++) {
        const target = clamp((fftDb[i] + 96) / 96, 0, 1);
        const alpha = target > this.smoothFft[i] ? 0.55 : 0.24;
        this.smoothFft[i] += (target - this.smoothFft[i]) * alpha;
        this.peakFft[i] = Math.max(this.smoothFft[i], this.peakFft[i] - decay);
      }
    }

    this.ensureBackSize();
    const bCtx = this.wfBack.getContext('2d');
    if (bCtx) {
      const bw = this.wfBack.width;
      const bh = this.wfBack.height;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const scrollDt =
        this.lastScrollMs > 0
          ? Math.min(0.25, Math.max(0, (now - this.lastScrollMs) / 1000))
          : 1 / 60;
      this.lastScrollMs = now;
      this.scrollAccum += scrollDt * kWaterfallPxPerSec * dpr;
      const step = Math.floor(this.scrollAccum);
      if (step >= 1) {
        this.scrollAccum -= step;
        const clampedStep = Math.min(bw - 1, step);
        bCtx.drawImage(
          this.wfBack,
          clampedStep,
          0,
          bw - clampedStep,
          bh,
          0,
          0,
          bw - clampedStep,
          bh,
        );
        for (let y = 0; y < bh; y += 2) {
          const frac = (bh - 1 - y) / bh;
          const idx = Math.min(n - 1, Math.floor(frac * n));
          bCtx.fillStyle = thermalColor(this.smoothFft[idx]);
          bCtx.fillRect(bw - clampedStep, y, clampedStep, 2);
        }
      }
    }
    this.wfHasData = true;
    this.paintWaterfall();
  }

  pushWaveform(rawPeaks: number[] | undefined): void {
    if (!rawPeaks?.length) {
      this.paintWaveform();
      return;
    }
    // Fixed output slice length after rising zero-crossing trigger avoids resizing/jitter.
    const fixedLen = Math.max(16, Math.floor(rawPeaks.length * 0.6));
    const searchLimit = Math.max(1, rawPeaks.length - fixedLen);
    let trig = 0;
    for (let i = 1; i < searchLimit; i++) {
      if (rawPeaks[i - 1] < 0 && rawPeaks[i] >= 0) {
        trig = i;
        break;
      }
    }
    if (this.smoothPeaks.length !== fixedLen) {
      this.smoothPeaks = new Float32Array(fixedLen);
      for (let i = 0; i < fixedLen; i++) {
        this.smoothPeaks[i] = clamp(rawPeaks[trig + i] ?? 0, -1, 1);
      }
    } else {
      for (let i = 0; i < fixedLen; i++) {
        const target = clamp(rawPeaks[trig + i] ?? 0, -1, 1);
        this.smoothPeaks[i] += (target - this.smoothPeaks[i]) * 0.45;
      }
    }
    this.oscHasData = true;
    this.paintWaveform();
  }

  setWaterfall(enabled: boolean): void {
    this.showHistory = enabled;
    this.paintWaterfall();
  }

  private position(hz: number): number {
    return Math.log(clamp(hz, kMinHz, this.maxHz) / kMinHz) / Math.log(this.maxHz / kMinHz);
  }

  private paintCurve(ctx: CanvasRenderingContext2D, w: number, h: number): void {
    const left = 39;
    const right = w - 21;
    const top = 18;
    const bottom = h - 29;
    const width = right - left;
    const height = bottom - top;
    const xAt = (hz: number) => left + width * this.position(hz);
    const yAt = (value: number) => bottom - height * value;
    ctx.font = `11px ${this.theme.fontMono}`;
    ctx.fillStyle = this.theme.muted;
    ctx.strokeStyle = 'rgba(244, 238, 225, 0.09)';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    ctx.beginPath();
    for (let db = 0; db >= -96; db -= height < 200 ? 24 : 16) {
      const y = Math.round(yAt(1 + db / 96)) + 0.5;
      ctx.fillText(db === 0 ? '0 dB' : String(db), left - 8, y);
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
    }
    ctx.textAlign = 'center';
    const ticks =
      width < 480
        ? [40, 100, 250, 500, 1000, 2000, 4000, 8000]
        : [40, 60, 100, 150, 250, 400, 600, 1000, 1500, 2500, 4000, 6000, 8000];
    let lastX = -100;
    for (const tick of ticks) {
      const x = Math.round(xAt(tick)) + 0.5;
      if (tick > this.maxHz || x - lastX < 32) continue;
      ctx.moveTo(x, top);
      ctx.lineTo(x, bottom);
      const label = tick >= 1000 ? tick / 1000 + 'k' : String(tick);
      ctx.fillText(label, x, bottom + 17);
      lastX = x;
    }
    ctx.stroke();

    const n = this.smoothFft.length;
    if (!n) return;
    const path = (values: Float32Array) => {
      const p = new Path2D();
      const step = width / n;
      p.moveTo(left, yAt(values[0]));
      for (let i = 0; i < n; i++) {
        const x = left + step * i;
        const y = yAt(values[i]);
        const next = yAt(values[Math.min(n - 1, i + 1)]);
        p.quadraticCurveTo(x + step / 2, y, x + step, (y + next) / 2);
      }
      return p;
    };
    const curve = path(this.smoothFft);
    const fill = new Path2D(curve);
    fill.lineTo(right, bottom);
    fill.lineTo(left, bottom);
    fill.closePath();
    const gradient = ctx.createLinearGradient(0, top, 0, bottom);
    gradient.addColorStop(0, rgbaStr(this.theme.vocals, 0.56, [110, 232, 202]));
    gradient.addColorStop(0.55, rgbaStr(this.theme.vocals, 0.24, [110, 232, 202]));
    gradient.addColorStop(1, rgbaStr(this.theme.vocals, 0.025, [110, 232, 202]));
    ctx.fillStyle = gradient;
    ctx.fill(fill);

    ctx.strokeStyle = this.theme.bass;
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.2;
    ctx.stroke(path(this.peakFft));
    ctx.setLineDash([]);
    ctx.lineJoin = 'round';
    ctx.strokeStyle = this.theme.vocals;
    ctx.lineWidth = 2;
    ctx.stroke(curve);

    const marker = (x: number, label: string, hover = false) => {
      const i = clamp(Math.floor(((x - left) / width) * n), 0, n - 1);
      const y = yAt(this.smoothFft[i]);
      const text = hover
        ? label + '  ' + Math.round(this.smoothFft[i] * 96 - 96) + ' dB'
        : label;
      const tw = ctx.measureText(text).width + 14;
      const center = clamp(x, left + tw / 2, right - tw / 2);
      const cy = Math.max(13, y - 22);
      ctx.fillStyle = rgbaStr(this.theme.bg, 0.9, [23, 20, 26]);
      ctx.strokeStyle = rgbaStr(this.theme.vocals, 0.55, [110, 232, 202]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(center - tw / 2, cy - 10, tw, 20, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = this.theme.paper;
      ctx.fillText(text, center, cy);
      ctx.fillStyle = this.theme.vocals;
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, 2 * Math.PI);
      ctx.fill();
    };
    if (this.pointerX !== null && this.pointerX >= left && this.pointerX <= right) {
      const x = this.pointerX;
      const hz = kMinHz * (this.maxHz / kMinHz) ** ((x - left) / width);
      ctx.strokeStyle = 'rgba(244, 238, 225, 0.35)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, bottom);
      ctx.stroke();
      marker(x, Math.round(hz) + ' Hz', true);
    } else {
      const marked: number[] = [];
      for (const f of this.lastFreqs.slice(0, 4)) {
        const x = xAt(f.freq_hz);
        if (
          f.freq_hz < kMinHz ||
          f.freq_hz > this.maxHz ||
          marked.some((v) => Math.abs(v - x) < 52)
        ) {
          continue;
        }
        marker(x, f.note_name || midiName(f.nearest_midi));
        marked.push(x);
      }
    }
  }

  paintWaterfall(): void {
    if (!this.wfCanvas.clientWidth) return;
    const sized = this.sizeDisplay(this.wfCanvas);
    if (!sized) return;
    const { ctx, w, h } = sized;
    const overlayW = Math.min(180, Math.round(w * 0.24));
    const scrollW = Math.max(80, w - overlayW);

    ctx.fillStyle = this.theme.bg;
    ctx.fillRect(0, 0, w, h);
    if (!this.showHistory) {
      ctx.save();
      this.paintCurve(ctx, w, h);
      ctx.restore();
      return;
    }
    this.ensureBackSize();
    if (this.wfHasData) {
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(this.wfBack, 0, 0, this.wfBack.width, this.wfBack.height, 0, 0, scrollW, h);
    }

    // Horizontal musical-pitch guide lines with translucent backing pills.
    ctx.save();
    ctx.font = `10px ${this.theme.fontMono}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    for (const g of kPitchGuides) {
      if (g.hz > this.maxHz) continue;
      const y = h - this.position(g.hz) * h;
      const cy = clamp(y, 9, h - 9);
      ctx.strokeStyle = 'rgba(244, 238, 225, 0.08)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, Math.round(y) + 0.5);
      ctx.lineTo(w, Math.round(y) + 0.5);
      ctx.stroke();

      const tw = ctx.measureText(g.label).width + 8;
      ctx.fillStyle = rgbaStr(this.theme.bg, 0.72, [23, 20, 26]);
      ctx.beginPath();
      ctx.roundRect(4, cy - 6.5, tw, 13, 3);
      ctx.fill();
      ctx.fillStyle = rgbaStr(this.theme.paper, 0.78, [244, 238, 225]);
      ctx.fillText(g.label, 8, cy + 0.5);
    }

    // Divider between scrolling waterfall and live FFT curve pane.
    ctx.strokeStyle = 'rgba(244, 238, 225, 0.16)';
    ctx.beginPath();
    ctx.moveTo(scrollW + 0.5, 0);
    ctx.lineTo(scrollW + 0.5, h);
    ctx.stroke();

    // Live FFT magnitude profile + decaying peak-hold envelope.
    const n = this.smoothFft.length;
    if (n > 1) {
      ctx.beginPath();
      ctx.moveTo(scrollW, h);
      for (let y = h; y >= 0; y -= 2) {
        const idx = Math.min(n - 1, Math.floor(((h - y) / h) * n));
        const x = scrollW + this.smoothFft[idx] * (overlayW - 10);
        ctx.lineTo(x, y);
      }
      ctx.lineTo(scrollW, 0);
      ctx.closePath();
      ctx.fillStyle = rgbaStr(this.theme.bass, 0.18, [172, 148, 255]);
      ctx.fill();

      ctx.beginPath();
      for (let y = 0; y <= h; y += 2) {
        const idx = Math.min(n - 1, Math.floor(((h - y) / h) * n));
        const x = scrollW + this.smoothFft[idx] * (overlayW - 10);
        if (y === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = this.theme.bass;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.beginPath();
      for (let y = 0; y <= h; y += 3) {
        const idx = Math.min(n - 1, Math.floor(((h - y) / h) * n));
        const x = scrollW + this.peakFft[idx] * (overlayW - 10);
        if (y === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = rgbaStr(this.theme.paper, 0.45, [244, 238, 225]);
      ctx.lineWidth = 1;
      ctx.stroke();

      // Dominant harmonic peak markers snapped to smoothFft with label collision avoidance.
      const placedYs: number[] = [];
      const top = this.lastFreqs.slice(0, 4);
      for (const f of top) {
        if (f.freq_hz < kMinHz || f.freq_hz > this.maxHz) continue;
        const pos = this.position(f.freq_hz);
        const y = clamp(h - pos * h, 10, h - 10);
        const idx = clamp(Math.floor(pos * (n - 1)), 0, n - 1);
        const norm = this.smoothFft[idx];
        const px = scrollW + norm * (overlayW - 10);

        ctx.fillStyle = this.theme.paper;
        ctx.beginPath();
        ctx.arc(px, y, 2.5, 0, Math.PI * 2);
        ctx.fill();

        if (placedYs.some((py) => Math.abs(py - y) < 14)) continue;
        placedYs.push(y);
        const tag = f.note_name || midiName(f.nearest_midi);
        const tw = ctx.measureText(tag).width + 8;
        const tx = Math.min(w - tw - 4, px + 5);
        ctx.fillStyle = rgbaStr(this.theme.bg, 0.78, [23, 20, 26]);
        ctx.beginPath();
        ctx.roundRect(tx, y - 6.5, tw, 13, 3);
        ctx.fill();
        ctx.fillStyle = this.theme.paper;
        ctx.fillText(tag, tx + 4, y + 0.5);
      }
    }
    ctx.restore();
  }

  paintWaveform(): void {
    if (!this.oscCanvas.clientWidth) return;
    const sized = this.sizeDisplay(this.oscCanvas);
    if (!sized) return;
    const { ctx, w, h } = sized;
    ctx.fillStyle = this.theme.bg;
    ctx.fillRect(0, 0, w, h);

    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(244, 238, 225, 0.06)';
    for (const frac of [0.25, 0.75]) {
      const gy = Math.round(h * frac) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(244, 238, 225, 0.14)';
    const midY = Math.round(h / 2) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();

    if (!this.oscHasData || this.smoothPeaks.length < 2) return;
    const len = this.smoothPeaks.length;
    const denom = len - 1;

    // Subtle RMS envelope ribbon beneath waveform line.
    ctx.beginPath();
    for (let i = 0; i < len; i++) {
      const x = (i / denom) * w;
      const y = h / 2 - Math.abs(this.smoothPeaks[i]) * (h * 0.42);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let i = len - 1; i >= 0; i--) {
      const x = (i / denom) * w;
      const y = h / 2 + Math.abs(this.smoothPeaks[i]) * (h * 0.42);
      ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = rgbaStr(this.theme.bass, 0.14, [172, 148, 255]);
    ctx.fill();

    // Main zero-crossing-locked waveform trace.
    ctx.strokeStyle = this.theme.bass;
    ctx.lineWidth = 1.6;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let i = 0; i < len; i++) {
      const x = (i / denom) * w;
      const y = h / 2 - this.smoothPeaks[i] * (h * 0.42);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
}

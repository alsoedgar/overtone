import { clamp, midiName } from './api';
import type { DominantFreq } from './types';

function thermalColor(norm: number): string {
  const v = clamp(norm, 0, 1);
  if (v < 0.28) {
    const k = v / 0.28;
    return `rgb(${(16 + k * 52) | 0},${(16 + k * 24) | 0},${(18 + k * 14) | 0})`;
  }
  if (v < 0.62) {
    const k = (v - 0.28) / 0.34;
    return `rgb(${(68 + k * 161) | 0},${(40 + k * 129) | 0},${(32 + k * 28) | 0})`;
  }
  const k = (v - 0.62) / 0.38;
  return `rgb(${(229 + k * 26) | 0},${(169 + k * 74) | 0},${(60 + k * 180) | 0})`;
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
const kMaxHz = 12000;

function hzToNormY(hz: number): number {
  const safe = clamp(hz, kMinHz, kMaxHz);
  return Math.log(safe / kMinHz) / Math.log(kMaxHz / kMinHz);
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
  private oscHasData = false;
  private lastFrameMs = 0;

  constructor(wfCanvas: HTMLCanvasElement, oscCanvas: HTMLCanvasElement) {
    this.wfCanvas = wfCanvas;
    this.oscCanvas = oscCanvas;
    this.wfBack = document.createElement('canvas');
    this.wfBack.width = 760;
    this.wfBack.height = 240;
    this.clearBack();
  }

  private clearBack(): void {
    const ctx = this.wfBack.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#101012';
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
    this.smoothFft = new Float32Array(0);
    this.peakFft = new Float32Array(0);
    this.smoothPeaks = new Float32Array(0);
    this.lastFreqs = [];
    this.wfHasData = false;
    this.oscHasData = false;
    this.clearBack();
    this.paintWaterfall();
    this.paintWaveform();
  }

  pushSpectrum(
    fftDb: number[] | undefined,
    dominantFreqs?: DominantFreq[],
  ): void {
    if (dominantFreqs) this.lastFreqs = dominantFreqs;
    if (!fftDb?.length) return;
    const n = fftDb.length;
    if (this.smoothFft.length !== n) {
      this.smoothFft = new Float32Array(n);
      this.peakFft = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const val = clamp((fftDb[i] + 78) / 72, 0, 1);
        this.smoothFft[i] = val;
        this.peakFft[i] = val;
      }
    } else {
      const now = performance.now();
      const dt = Math.min(0.1, Math.max(0.01, (now - this.lastFrameMs) / 1000));
      this.lastFrameMs = now;
      const decay = 0.28 * dt;
      for (let i = 0; i < n; i++) {
        const target = clamp((fftDb[i] + 78) / 72, 0, 1);
        const alpha = target > this.smoothFft[i] ? 0.55 : 0.24;
        this.smoothFft[i] += (target - this.smoothFft[i]) * alpha;
        this.peakFft[i] = Math.max(this.smoothFft[i], this.peakFft[i] - decay);
      }
    }

    const bCtx = this.wfBack.getContext('2d');
    if (bCtx) {
      const bw = this.wfBack.width;
      const bh = this.wfBack.height;
      const step = 3;
      bCtx.drawImage(this.wfBack, step, 0, bw - step, bh, 0, 0, bw - step, bh);
      for (let y = 0; y < bh; y += 2) {
        const frac = (bh - 1 - y) / bh;
        const idx = Math.min(n - 1, Math.floor(frac * n));
        bCtx.fillStyle = thermalColor(this.smoothFft[idx]);
        bCtx.fillRect(bw - step, y, step, 2);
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
    // Rising zero-crossing trigger lock keeps steady tones from jittering sideways.
    let trig = 0;
    const searchLimit = Math.floor(rawPeaks.length * 0.4);
    for (let i = 1; i < searchLimit; i++) {
      if (rawPeaks[i - 1] < 0 && rawPeaks[i] >= 0) {
        trig = i;
        break;
      }
    }
    const len = Math.max(32, rawPeaks.length - trig);
    if (this.smoothPeaks.length !== len) {
      this.smoothPeaks = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        this.smoothPeaks[i] = clamp(rawPeaks[trig + i], -1, 1);
      }
    } else {
      for (let i = 0; i < len; i++) {
        const target = clamp(rawPeaks[trig + i], -1, 1);
        this.smoothPeaks[i] += (target - this.smoothPeaks[i]) * 0.45;
      }
    }
    this.oscHasData = true;
    this.paintWaveform();
  }

  paintWaterfall(): void {
    const sized = this.sizeDisplay(this.wfCanvas);
    if (!sized) return;
    const { ctx, w, h } = sized;
    const overlayW = Math.min(180, Math.round(w * 0.24));
    const scrollW = Math.max(80, w - overlayW);

    ctx.fillStyle = '#101012';
    ctx.fillRect(0, 0, w, h);
    if (this.wfHasData) {
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(this.wfBack, 0, 0, this.wfBack.width, this.wfBack.height, 0, 0, scrollW, h);
    }

    // Horizontal musical-pitch guide lines across both panes.
    ctx.save();
    ctx.font = '10px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textBaseline = 'middle';
    for (const g of kPitchGuides) {
      const y = h - hzToNormY(g.hz) * h;
      ctx.strokeStyle = 'rgba(237, 237, 240, 0.06)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, Math.round(y) + 0.5);
      ctx.lineTo(w, Math.round(y) + 0.5);
      ctx.stroke();
      ctx.fillStyle = 'rgba(200, 200, 208, 0.48)';
      ctx.fillText(g.label, 6, clamp(y, 8, h - 8));
    }

    // Divider between scrolling waterfall and live FFT curve pane.
    ctx.strokeStyle = 'rgba(237, 237, 240, 0.14)';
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
      ctx.fillStyle = 'rgba(229, 169, 60, 0.16)';
      ctx.fill();

      ctx.beginPath();
      for (let y = 0; y <= h; y += 2) {
        const idx = Math.min(n - 1, Math.floor(((h - y) / h) * n));
        const x = scrollW + this.smoothFft[idx] * (overlayW - 10);
        if (y === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = '#e5a93c';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.beginPath();
      for (let y = 0; y <= h; y += 3) {
        const idx = Math.min(n - 1, Math.floor(((h - y) / h) * n));
        const x = scrollW + this.peakFft[idx] * (overlayW - 10);
        if (y === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = 'rgba(244, 238, 225, 0.45)';
      ctx.lineWidth = 1;
      ctx.stroke();

      // Dominant harmonic peak markers labeled with note names.
      const top = this.lastFreqs.slice(0, 4);
      for (const f of top) {
        if (f.freq_hz < kMinHz || f.freq_hz > kMaxHz) continue;
        const y = clamp(h - hzToNormY(f.freq_hz) * h, 10, h - 10);
        const norm = clamp((f.db_fs + 78) / 72, 0.08, 0.96);
        const px = scrollW + norm * (overlayW - 10);
        ctx.fillStyle = '#f4eee1';
        ctx.beginPath();
        ctx.arc(px, y, 2.5, 0, Math.PI * 2);
        ctx.fill();
        const tag = f.note_name || midiName(f.nearest_midi);
        ctx.fillStyle = 'rgba(244, 238, 225, 0.9)';
        ctx.fillText(tag, Math.min(w - 28, px + 6), y);
      }
    }
    ctx.restore();
  }

  paintWaveform(): void {
    const sized = this.sizeDisplay(this.oscCanvas);
    if (!sized) return;
    const { ctx, w, h } = sized;
    ctx.fillStyle = '#101012';
    ctx.fillRect(0, 0, w, h);

    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(237, 237, 240, 0.05)';
    for (const frac of [0.25, 0.75]) {
      const gy = Math.round(h * frac) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(237, 237, 240, 0.12)';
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
    ctx.fillStyle = 'rgba(229, 169, 60, 0.11)';
    ctx.fill();

    // Main zero-crossing-locked waveform trace.
    ctx.strokeStyle = '#e5a93c';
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

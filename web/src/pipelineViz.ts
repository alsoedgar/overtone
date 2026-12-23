import { clamp, midiName } from './api';
import type { AnalysisSnapshot, ScoreData, ScoreNoteEvent } from './types';

export interface PipelineVizState {
  snapshot: AnalysisSnapshot | null;
  score: ScoreData | null;
  timeSec: number;
  isPlaying: boolean;
  separatorName: string;
  transcriberName: string;
  deviceLabel: string;
  sampleRate: number;
  fftSize?: number;
  stemPresence?: Record<string, boolean>;
  liveWaveform?: Float32Array | number[] | null;
}

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface StemSpec {
  key: string;
  label: string;
  color: string;
}

interface LiveActivationSlice {
  timeSec: number;
  pitches: number[];
}

interface BandZone {
  label: string;
  shortLabel: string;
  minHz: number;
  maxHz: number;
  tint: string;
  stroke: string;
}

let FONT_SANS = 'system-ui, -apple-system, sans-serif';
let FONT_MONO = 'ui-monospace, Consolas, monospace';

const COLORS = {
  bg: '#17141a',
  panelTop: '#1f1b24',
  panelBottom: '#19151d',
  panelBorder: '#342c3c',
  panelBorderActive: 'rgba(110, 232, 202, 0.34)',
  hairline: 'rgba(244, 238, 225, 0.08)',
  hairlineSoft: 'rgba(244, 238, 225, 0.045)',
  hairlineStrong: 'rgba(244, 238, 225, 0.16)',
  text: '#f4eee1',
  textSec: '#c4b8ac',
  textMuted: '#998c84',
  paper: '#f4eee1',
  amber: '#6ee8ca',
  amberBright: '#f2c66d',
  amberDim: 'rgba(110, 232, 202, 0.22)',
  amberSoft: 'rgba(110, 232, 202, 0.11)',
  cyan: '#7fb5ff',
  copper: '#f7b878',
  bronze: '#ac94ff',
  coral: '#f58a9d',
  emerald: '#7ed0f5',
  noise: '#8c817b',
  ok: '#6ee8ca',
};

const CANONICAL_STEMS: StemSpec[] = [
  { key: 'vocals', label: 'Vocals', color: COLORS.amber },
  { key: 'guitar', label: 'Guitar', color: COLORS.copper },
  { key: 'piano', label: 'Piano', color: COLORS.cyan },
  { key: 'bass', label: 'Bass', color: COLORS.bronze },
  { key: 'drums', label: 'Drums', color: COLORS.coral },
  { key: 'other', label: 'Other', color: COLORS.emerald },
];

const BAND_ZONES: BandZone[] = [
  {
    label: 'Bass',
    shortLabel: 'Bass',
    minHz: 40,
    maxHz: 250,
    tint: 'rgba(172, 148, 255, 0.07)',
    stroke: 'rgba(172, 148, 255, 0.18)',
  },
  {
    label: 'Guitar/Keys/Vocals',
    shortLabel: 'Gtr/Vox',
    minHz: 250,
    maxHz: 1200,
    tint: 'rgba(110, 232, 202, 0.06)',
    stroke: 'rgba(110, 232, 202, 0.18)',
  },
  {
    label: 'Presence',
    shortLabel: 'Pres',
    minHz: 1200,
    maxHz: 3500,
    tint: 'rgba(247, 184, 120, 0.055)',
    stroke: 'rgba(247, 184, 120, 0.18)',
  },
  {
    label: 'Harmonics',
    shortLabel: 'Harm',
    minHz: 3500,
    maxHz: 8000,
    tint: 'rgba(126, 208, 245, 0.05)',
    stroke: 'rgba(126, 208, 245, 0.16)',
  },
];

const STAGE_LABELS_FULL = [
  '1. Audio Frame',
  '2. Hann + FFT',
  '3. Stem Split',
  '4. Note Model',
  '5. Score & Tab',
];

const STAGE_LABELS_COMPACT = [
  '1 Frame',
  '2 Hann·FFT',
  '3 Stems',
  '4 Notes',
  '5 Score',
];

const SPEC_MIN_DISP_HZ = 40;
const SPEC_MAX_DISP_HZ = 8000;
const SPEC_DB_FLOOR = -96;
const SPEC_DB_CEIL = 0;
const WAVE_SAMPLES = 96;
const MAX_FFT_BARS = 72;
const HEATMAP_WINDOW_SEC = 4.8;
const BLACK_KEY_PCS = new Set([1, 3, 6, 8, 10]);

function roundRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rad = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.arcTo(x + w, y, x + w, y + rad, rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.arcTo(x + w, y + h, x + w - rad, y + h, rad);
  ctx.lineTo(x + rad, y + h);
  ctx.arcTo(x, y + h, x, y + h - rad, rad);
  ctx.lineTo(x, y + rad);
  ctx.arcTo(x, y, x + rad, y, rad);
  ctx.closePath();
}

function truncateText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number,
): string {
  if (maxWidth <= 0) return '';
  if (ctx.measureText(text).width <= maxWidth) return text;
  const ell = '…';
  if (ctx.measureText(ell).width > maxWidth) return '';
  let lo = 0;
  let hi = text.length;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (ctx.measureText(text.slice(0, mid) + ell).width <= maxWidth) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return text.slice(0, lo) + ell;
}

function dbToNorm(db: number): number {
  if (!Number.isFinite(db)) return 0;
  return clamp((db - SPEC_DB_FLOOR) / (SPEC_DB_CEIL - SPEC_DB_FLOOR), 0, 1);
}

function hzToSpecNorm(hz: number): number {
  const safe = clamp(hz, SPEC_MIN_DISP_HZ, SPEC_MAX_DISP_HZ);
  return (
    Math.log(safe / SPEC_MIN_DISP_HZ) /
    Math.log(SPEC_MAX_DISP_HZ / SPEC_MIN_DISP_HZ)
  );
}

function normToDispHz(norm: number): number {
  return (
    SPEC_MIN_DISP_HZ *
    Math.pow(SPEC_MAX_DISP_HZ / SPEC_MIN_DISP_HZ, clamp(norm, 0, 1))
  );
}

function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

function readCssToken(el: Element, name: string, fallback: string): string {
  if (typeof getComputedStyle !== 'function') return fallback;
  const val = getComputedStyle(el).getPropertyValue(name).trim();
  return val || fallback;
}

function syncThemeColors(el: Element): void {
  COLORS.bg = readCssToken(el, '--scope-bg', '#17141a');
  COLORS.amber = readCssToken(el, '--stem-vocals', '#6ee8ca');
  COLORS.copper = readCssToken(el, '--stem-guitar', '#f7b878');
  COLORS.cyan = readCssToken(el, '--stem-piano', '#7fb5ff');
  COLORS.bronze = readCssToken(el, '--stem-bass', '#ac94ff');
  COLORS.coral = readCssToken(el, '--stem-drums', '#f58a9d');
  COLORS.emerald = readCssToken(el, '--stem-other', '#7ed0f5');
  COLORS.paper = readCssToken(el, '--paper', '#f4eee1');
  FONT_SANS = readCssToken(el, '--font-sans', 'system-ui, -apple-system, sans-serif');
  FONT_MONO = readCssToken(el, '--font-mono', 'ui-monospace, Consolas, monospace');
  CANONICAL_STEMS[0].color = COLORS.amber;
  CANONICAL_STEMS[1].color = COLORS.copper;
  CANONICAL_STEMS[2].color = COLORS.cyan;
  CANONICAL_STEMS[3].color = COLORS.bronze;
  CANONICAL_STEMS[4].color = COLORS.coral;
  CANONICAL_STEMS[5].color = COLORS.emerald;
}

function hexWithAlpha(hex: string, alpha: number): string {
  const a = clamp(alpha, 0, 1);
  const c = hex.trim();
  const rgbMatch = c.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i);
  if (rgbMatch) {
    return `rgba(${Math.round(Number(rgbMatch[1]))},${Math.round(Number(rgbMatch[2]))},${Math.round(Number(rgbMatch[3]))},${a.toFixed(3)})`;
  }
  if (!c.startsWith('#') || (c.length !== 7 && c.length !== 4)) {
    return `rgba(229,169,60,${a.toFixed(3)})`;
  }
  const full =
    c.length === 4
      ? `#${c[1]}${c[1]}${c[2]}${c[2]}${c[3]}${c[3]}`
      : c;
  const r = parseInt(full.slice(1, 3), 16);
  const g = parseInt(full.slice(3, 5), 16);
  const b = parseInt(full.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${a.toFixed(3)})`;
}

function noteColorForInstrument(instrument: string | undefined): string {
  if (!instrument) return COLORS.amber;
  const key = instrument.toLowerCase();
  if (key.includes('piano') || key.includes('key') || key.includes('synth')) {
    return COLORS.cyan;
  }
  if (key.includes('guitar') || key.includes('gtr')) return COLORS.copper;
  if (key.includes('bass')) return COLORS.bronze;
  if (key.includes('drum') || key.includes('perc')) return COLORS.coral;
  if (key.includes('other') || key.includes('pad') || key.includes('string')) {
    return COLORS.emerald;
  }
  return COLORS.amber;
}

function compactModelLabel(raw: string, fallback: string): string {
  const clean = (raw || '').trim();
  if (!clean) return fallback;
  return clean
    .replace(/\s*\([^)]*\)/g, '')
    .replace(/\s*v\d+(\.\d+)*$/i, '')
    .trim() || clean;
}

function resampleWaveform(
  src: Float32Array | number[],
  target: Float32Array,
): void {
  const n = src.length;
  const m = target.length;
  if (n < 2 || m < 2) return;
  for (let i = 0; i < m; i++) {
    const pos = (i / (m - 1)) * (n - 1);
    const i0 = Math.floor(pos);
    const i1 = Math.min(n - 1, i0 + 1);
    const t = pos - i0;
    const v0 = Number.isFinite(src[i0]) ? src[i0] : 0;
    const v1 = Number.isFinite(src[i1]) ? src[i1] : 0;
    target[i] = clamp(v0 + (v1 - v0) * t, -1, 1);
  }
}

export class PipelineVisualizer {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly resizeObserver: ResizeObserver | null = null;

  private width = 0;
  private height = 0;
  private dpr = 1;
  private destroyed = false;

  private state: PipelineVizState = {
    snapshot: null,
    score: null,
    timeSec: 0,
    isPlaying: false,
    separatorName: '',
    transcriberName: '',
    deviceLabel: 'CPU',
    sampleRate: 44100,
    fftSize: 2048,
  };

  private rafId: number | null = null;
  private lastFrameMs = 0;
  private animTimeSec = 0;
  private lastUpdateMs = 0;
  private lastStateTimeSec = 0;

  // Smoothed DSP visualization buffers.
  private readonly hannCurve = new Float32Array(WAVE_SAMPLES);
  private readonly waveTarget = new Float32Array(WAVE_SAMPLES);
  private readonly waveSmooth = new Float32Array(WAVE_SAMPLES);
  private readonly fftTarget = new Float32Array(MAX_FFT_BARS);
  private readonly fftSmooth = new Float32Array(MAX_FFT_BARS);
  private readonly fftPeak = new Float32Array(MAX_FFT_BARS);
  private readonly stemSmooth = new Float32Array(CANONICAL_STEMS.length);
  private readonly stemTarget = new Float32Array(CANONICAL_STEMS.length);
  private hpnSmooth: [number, number, number] = [0.6, 0.25, 0.15];
  private hpnTarget: [number, number, number] = [0.6, 0.25, 0.15];

  private peakFreqHz = 0;
  private peakFreqLabel = '';
  private peakFreqDb = SPEC_DB_FLOOR;
  private hasLiveWave = false;
  private hasSpectrum = false;
  private hasDecomp = false;

  // Rolling live activation history for real-time mic/tab audio heatmaps.
  private liveHistory: LiveActivationSlice[] = [];
  private lastLivePushTime = -Infinity;
  private lastLiveWallMs = 0;
  private virtualLiveClock = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    syncThemeColors(canvas);

    for (let i = 0; i < WAVE_SAMPLES; i++) {
      this.hannCurve[i] =
        0.5 * (1 - Math.cos((2 * Math.PI * i) / (WAVE_SAMPLES - 1)));
    }

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => {
        if (!this.destroyed) {
          this.resize();
        }
      });
      this.resizeObserver.observe(canvas);
    }

    this.resize();
    this.draw(0);
  }

  update(state: PipelineVizState): void {
    if (this.destroyed) return;
    const now = performance.now();
    this.state = state;
    this.lastUpdateMs = now;
    this.lastStateTimeSec = Number.isFinite(state.timeSec) ? state.timeSec : 0;

    // 1. Waveform buffer target (prefer live audio frame over snapshot peaks).
    const waveSrc =
      state.liveWaveform && state.liveWaveform.length >= 8
        ? state.liveWaveform
        : state.snapshot?.waveform_peaks &&
            state.snapshot.waveform_peaks.length >= 8
          ? state.snapshot.waveform_peaks
          : null;
    if (waveSrc) {
      resampleWaveform(waveSrc, this.waveTarget);
      if (!this.hasLiveWave) {
        this.waveSmooth.set(this.waveTarget);
      }
      this.hasLiveWave = true;
    }

    // 2. FFT spectrum target resampled onto 40 Hz -> 8 kHz log grid.
    const spec = state.snapshot?.spectrum;
    if (spec?.fft_db && spec.fft_db.length >= 4) {
      const bins = spec.fft_db;
      const specMin = Math.max(20, spec.min_hz ?? 40);
      const specMax = Math.max(specMin + 100, spec.max_hz ?? 12000);
      const logSpan = Math.log(specMax / specMin);
      const n = bins.length;
      let maxNorm = -1;
      let maxHz = 0;
      let maxDb = SPEC_DB_FLOOR;

      for (let i = 0; i < MAX_FFT_BARS; i++) {
        const hzLo = normToDispHz(i / MAX_FFT_BARS);
        const hzHi = normToDispHz((i + 1) / MAX_FFT_BARS);
        const idxLo = clamp(
          Math.floor((Math.log(Math.max(specMin, hzLo) / specMin) / logSpan) * (n - 1)),
          0,
          n - 1,
        );
        const idxHi = clamp(
          Math.ceil((Math.log(Math.max(specMin, hzHi) / specMin) / logSpan) * (n - 1)),
          idxLo,
          n - 1,
        );
        let peakDb = SPEC_DB_FLOOR;
        for (let k = idxLo; k <= idxHi; k++) {
          const val = bins[k];
          if (Number.isFinite(val) && val > peakDb) {
            peakDb = val;
          }
        }
        const norm = dbToNorm(peakDb);
        this.fftTarget[i] = norm;
        if (!this.hasSpectrum) {
          this.fftSmooth[i] = norm;
          this.fftPeak[i] = norm;
        }
        if (norm > maxNorm) {
          maxNorm = norm;
          maxHz = Math.sqrt(hzLo * hzHi);
          maxDb = peakDb;
        }
      }
      this.hasSpectrum = true;

      const dom = state.snapshot?.dominant_freqs?.[0];
      if (dom && Number.isFinite(dom.freq_hz) && dom.freq_hz >= 25) {
        this.peakFreqHz = dom.freq_hz;
        this.peakFreqDb = Number.isFinite(dom.db_fs) ? dom.db_fs : maxDb;
        const nName = dom.note_name || midiName(dom.nearest_midi);
        this.peakFreqLabel = `${nName} · ${dom.freq_hz >= 1000 ? `${(dom.freq_hz / 1000).toFixed(2)}k` : dom.freq_hz.toFixed(1)} Hz`;
      } else if (maxNorm > 0.08 && maxHz > 0) {
        const midi = Math.round(69 + 12 * Math.log2(maxHz / 440));
        this.peakFreqHz = maxHz;
        this.peakFreqDb = maxDb;
        this.peakFreqLabel = `${midiName(midi)} · ${maxHz >= 1000 ? `${(maxHz / 1000).toFixed(2)}k` : maxHz.toFixed(1)} Hz`;
      } else {
        this.peakFreqLabel = '';
      }
    }

    // 3. Decomposition H/P/N and per-stem energy targets.
    const decomp = state.snapshot?.decomposition;
    if (decomp) {
      const h = Math.max(0, decomp.harmonic_ratio || 0);
      const p = Math.max(0, decomp.percussive_ratio || 0);
      const ns = Math.max(0, decomp.noise_ratio || 0);
      const sum = h + p + ns;
      if (sum > 1e-4) {
        this.hpnTarget = [h / sum, p / sum, ns / sum];
        if (!this.hasDecomp) {
          this.hpnSmooth = [...this.hpnTarget] as [number, number, number];
        }
      }

      const stemList = decomp.stems ?? [];
      for (let i = 0; i < CANONICAL_STEMS.length; i++) {
        const key = CANONICAL_STEMS[i].key;
        const found = stemList.find((s) => s.name.toLowerCase() === key);
        const ratio = found ? clamp(found.energy_ratio || 0, 0, 1) : 0;
        this.stemTarget[i] = ratio;
        if (!this.hasDecomp) {
          this.stemSmooth[i] = ratio;
        }
      }
      this.hasDecomp = true;
    }

    // 4. Record live active-note slices for scrolling heatmap fallback using actual wall-clock delta.
    const activeNotes = state.snapshot?.active_notes;
    if (activeNotes && activeNotes.length > 0) {
      const sounding = activeNotes
        .filter((n) => n.is_active_now && Number.isFinite(n.midi_pitch))
        .map((n) => Math.round(n.midi_pitch));
      if (now - this.lastLivePushTime >= 55) {
        const wallDt =
          this.lastLiveWallMs > 0
            ? clamp((now - this.lastLiveWallMs) / 1000, 0.01, 0.5)
            : 0.055;
        this.lastLiveWallMs = now;
        this.virtualLiveClock =
          state.isPlaying && state.timeSec > 0
            ? state.timeSec
            : this.virtualLiveClock + wallDt;
        this.liveHistory.push({
          timeSec: this.virtualLiveClock,
          pitches: sounding,
        });
        this.lastLivePushTime = now;
        const cutoff = this.virtualLiveClock - HEATMAP_WINDOW_SEC - 1.0;
        while (
          this.liveHistory.length > 0 &&
          this.liveHistory[0].timeSec < cutoff
        ) {
          this.liveHistory.shift();
        }
      }
    }

    this.ensureLoop();
  }

  clear(): void {
    this.state = {
      ...this.state,
      snapshot: null,
      score: null,
      timeSec: 0,
      isPlaying: false,
      liveWaveform: null,
      stemPresence: undefined,
    };
    this.waveTarget.fill(0);
    this.waveSmooth.fill(0);
    this.fftTarget.fill(0);
    this.fftSmooth.fill(0);
    this.fftPeak.fill(0);
    this.stemTarget.fill(0);
    this.stemSmooth.fill(0);
    this.hpnTarget = [0.6, 0.25, 0.15];
    this.hpnSmooth = [0.6, 0.25, 0.15];
    this.peakFreqHz = 0;
    this.peakFreqLabel = '';
    this.peakFreqDb = SPEC_DB_FLOOR;
    this.hasLiveWave = false;
    this.hasSpectrum = false;
    this.hasDecomp = false;
    this.liveHistory = [];
    this.lastLivePushTime = -Infinity;
    this.lastLiveWallMs = 0;
    this.virtualLiveClock = 0;
    this.stopLoop();
    this.draw(0);
  }

  resize(): void {
    if (this.destroyed || !this.ctx) return;
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(240, Math.round(rect.width || this.canvas.clientWidth || 640));
    const h = Math.max(200, Math.round(rect.height || this.canvas.clientHeight || 360));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (this.width !== w || this.height !== h || this.dpr !== dpr) {
      this.width = w;
      this.height = h;
      this.dpr = dpr;
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
    }
    this.draw(0);
  }

  destroy(): void {
    this.destroyed = true;
    this.stopLoop();
    this.resizeObserver?.disconnect();
  }

  private ensureLoop(): void {
    if (this.destroyed || this.rafId !== null) return;
    this.lastFrameMs = performance.now();
    this.rafId = requestAnimationFrame(this.tick);
  }

  private stopLoop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private tick = (nowMs: number): void => {
    this.rafId = null;
    if (this.destroyed) return;
    const dt = clamp((nowMs - this.lastFrameMs) / 1000, 0.001, 0.08);
    this.lastFrameMs = nowMs;

    if (this.state.isPlaying) {
      this.animTimeSec += dt;
    }

    const settling = this.stepSmoothing(dt);
    this.draw(dt);

    if (this.state.isPlaying || settling) {
      this.rafId = requestAnimationFrame(this.tick);
    }
  };

  private stepSmoothing(dt: number): boolean {
    const waveAlpha = 1 - Math.exp(-22 * dt);
    const atkAlpha = 1 - Math.exp(-26 * dt);
    const relAlpha = 1 - Math.exp(-8.5 * dt);
    const peakDecay = 0.24 * dt;
    const stemAlpha = 1 - Math.exp(-10 * dt);
    let maxDiff = 0;

    for (let i = 0; i < WAVE_SAMPLES; i++) {
      const diff = this.waveTarget[i] - this.waveSmooth[i];
      this.waveSmooth[i] += diff * waveAlpha;
      const absDiff = Math.abs(diff);
      if (absDiff > maxDiff) maxDiff = absDiff;
    }

    for (let i = 0; i < MAX_FFT_BARS; i++) {
      const diff = this.fftTarget[i] - this.fftSmooth[i];
      this.fftSmooth[i] += diff * (diff > 0 ? atkAlpha : relAlpha);
      const nextPeak = Math.max(this.fftSmooth[i], this.fftPeak[i] - peakDecay);
      const peakDiff = Math.abs(nextPeak - this.fftPeak[i]);
      this.fftPeak[i] = nextPeak;
      const absDiff = Math.abs(diff);
      if (absDiff > maxDiff) maxDiff = absDiff;
      if (peakDiff > maxDiff) maxDiff = peakDiff;
    }

    for (let i = 0; i < CANONICAL_STEMS.length; i++) {
      const diff = this.stemTarget[i] - this.stemSmooth[i];
      this.stemSmooth[i] += diff * stemAlpha;
      const absDiff = Math.abs(diff);
      if (absDiff > maxDiff) maxDiff = absDiff;
    }

    for (let i = 0; i < 3; i++) {
      const diff = this.hpnTarget[i] - this.hpnSmooth[i];
      this.hpnSmooth[i] += diff * stemAlpha;
      const absDiff = Math.abs(diff);
      if (absDiff > maxDiff) maxDiff = absDiff;
    }

    return maxDiff > 0.002;
  }

  private hasAnyData(): boolean {
    return (
      this.state.snapshot !== null ||
      this.hasLiveWave ||
      this.hasSpectrum ||
      this.hasDecomp ||
      Boolean(this.state.score?.notes && this.state.score.notes.length > 0)
    );
  }

  private currentDisplayTimeSec(): number {
    if (!this.state.isPlaying) return this.lastStateTimeSec;
    const elapsedSinceUpdate = clamp(
      (performance.now() - this.lastUpdateMs) / 1000,
      0,
      0.35,
    );
    return this.lastStateTimeSec + elapsedSinceUpdate;
  }

  private isStemPresent(key: string): boolean | undefined {
    const map = this.state.stemPresence;
    if (!map) return undefined;
    if (key in map) return map[key];
    const lower = key.toLowerCase();
    for (const k of Object.keys(map)) {
      if (k.toLowerCase() === lower) return map[k];
    }
    return undefined;
  }

  private draw(_dt: number): void {
    const ctx = this.ctx;
    if (!ctx || this.width <= 0 || this.height <= 0) return;
    syncThemeColors(this.canvas);

    const w = this.width;
    const h = this.height;
    const dpr = this.dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Clear with graphite studio background.
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle radial ambient warmth when playing.
    if (this.state.isPlaying) {
      const glow = ctx.createRadialGradient(
        w * 0.5,
        h * 0.08,
        10,
        w * 0.5,
        h * 0.08,
        Math.max(w * 0.65, 320),
      );
      glow.addColorStop(0, 'rgba(110, 232, 202, 0.055)');
      glow.addColorStop(1, 'rgba(110, 232, 202, 0)');
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, w, h);
    }

    const pad = w < 720 ? 8 : 10;
    const gap = w < 720 ? 6 : 8;
    const stripH = h < 320 ? 30 : 36;
    const stripRect: Rect = { x: pad, y: pad, w: w - pad * 2, h: stripH };

    this.drawPipelineStrip(ctx, stripRect);

    const gridTop = stripRect.y + stripRect.h + (h < 320 ? 6 : 8);
    const gridH = Math.max(120, h - gridTop - pad);
    const colW = (w - pad * 2 - gap) / 2;
    const rowH = (gridH - gap) / 2;

    const p1: Rect = { x: pad, y: gridTop, w: colW, h: rowH };
    const p2: Rect = { x: pad + colW + gap, y: gridTop, w: colW, h: rowH };
    const p3: Rect = { x: pad, y: gridTop + rowH + gap, w: colW, h: rowH };
    const p4: Rect = {
      x: pad + colW + gap,
      y: gridTop + rowH + gap,
      w: colW,
      h: rowH,
    };

    const hasData = this.hasAnyData();

    this.drawHannPanel(ctx, p1, hasData);
    this.drawFftPanel(ctx, p2, hasData);
    this.drawStemsPanel(ctx, p3, hasData);
    this.drawHeatmapPanel(ctx, p4, hasData);

    if (!hasData) {
      this.drawEmptyOverlay(ctx, {
        x: pad,
        y: gridTop,
        w: w - pad * 2,
        h: gridH,
      });
    }
  }

  private drawPipelineStrip(ctx: CanvasRenderingContext2D, r: Rect): void {
    ctx.save();
    roundRectPath(ctx, r.x, r.y, r.w, r.h, 7);
    ctx.fillStyle = '#18181b';
    ctx.fill();
    ctx.strokeStyle = this.state.isPlaying
      ? 'rgba(110, 232, 202, 0.24)'
      : COLORS.panelBorder;
    ctx.lineWidth = 1;
    ctx.stroke();

    const noteCount = this.state.score?.notes?.length ?? 0;
    const fftSize = this.state.fftSize ?? 2048;
    const srKhz =
      this.state.sampleRate > 0
        ? `${(this.state.sampleRate / 1000).toFixed(this.state.sampleRate % 1000 === 0 ? 0 : 1)} kHz`
        : '44.1 kHz';
    const deviceRaw = (this.state.deviceLabel || 'CPU').trim();

    const compact = r.w < 840;
    const ultraCompact = r.w < 680;
    const labels = compact ? STAGE_LABELS_COMPACT : STAGE_LABELS_FULL;

    // Build right-side spec chips prioritizing key telemetry on smaller widths.
    const allChips: Array<{ text: string; accent?: boolean }> = [];
    if (deviceRaw) {
      allChips.push({
        text: ultraCompact ? truncateText(ctx, deviceRaw, 58) || deviceRaw : deviceRaw,
        accent: /gpu|dml|cuda|metal|directml/i.test(deviceRaw),
      });
    }
    allChips.push({ text: ultraCompact ? `FFT ${fftSize}` : `FFT ${fftSize}` });
    if (!ultraCompact || r.w >= 610) {
      allChips.push({ text: srKhz });
    }
    if (!compact || noteCount > 0) {
      if (!ultraCompact) {
        allChips.push({
          text: `${noteCount} ${noteCount === 1 ? 'note' : 'notes'}`,
        });
      }
    }

    ctx.font = `500 ${compact ? 9.5 : 10}px ${FONT_MONO}`;
    const chipGap = 4;
    const chipPadX = compact ? 5 : 7;
    const chipH = Math.min(20, r.h - 10);

    // Measure chips and drop trailing optional ones if strip is tight.
    const chips: Array<{ text: string; w: number; accent?: boolean }> = [];
    const innerPad = compact ? 6 : 9;
    const minStagesW = compact ? 372 : 520;
    let chipsTotalW = 0;
    const maxChipsW = Math.max(0, r.w - innerPad * 2 - minStagesW - 10);
    for (const c of allChips) {
      const cw = Math.ceil(ctx.measureText(c.text).width) + chipPadX * 2;
      const needed = chips.length === 0 ? cw : cw + chipGap;
      if (chipsTotalW + needed <= maxChipsW) {
        chips.push({ text: c.text, w: cw, accent: c.accent });
        chipsTotalW += needed;
      }
    }

    // Draw right-aligned spec chips.
    let chipX = r.x + r.w - innerPad;
    const chipY = r.y + (r.h - chipH) / 2;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    for (let i = chips.length - 1; i >= 0; i--) {
      const chip = chips[i];
      chipX -= chip.w;
      roundRectPath(ctx, chipX, chipY, chip.w, chipH, 4);
      ctx.fillStyle = chip.accent
        ? 'rgba(110, 232, 202, 0.14)'
        : 'rgba(237, 237, 240, 0.045)';
      ctx.fill();
      ctx.strokeStyle = chip.accent
        ? 'rgba(110, 232, 202, 0.42)'
        : 'rgba(237, 237, 240, 0.11)';
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = chip.accent ? COLORS.amberBright : COLORS.textSec;
      ctx.fillText(chip.text, chipX + chip.w / 2, chipY + chipH / 2 + 0.5);
      chipX -= chipGap;
    }

    // Draw 5 connected stage pills in the remaining left area.
    const stagesRight =
      chips.length > 0 ? chipX - (compact ? 6 : 10) : r.x + r.w - innerPad;
    const availW = Math.max(240, stagesRight - (r.x + innerPad));
    const arrowW = compact ? 10 : 18;
    const pillCount = labels.length;
    const pillH = Math.min(22, r.h - 10);
    const pillY = r.y + (r.h - pillH) / 2;

    ctx.font = `600 ${compact ? 9.5 : 10.5}px ${FONT_SANS}`;
    const rawPillWidths = labels.map((lbl) =>
      Math.ceil(ctx.measureText(lbl).width) + (compact ? 18 : 22),
    );
    const totalNeeded =
      rawPillWidths.reduce((a, b) => a + b, 0) + arrowW * (pillCount - 1);
    const scale = totalNeeded > availW ? availW / totalNeeded : 1;

    const stageActive = [
      this.hasLiveWave,
      this.hasSpectrum,
      this.hasDecomp,
      (this.state.score?.notes?.length ?? 0) > 0 ||
        (this.state.snapshot?.active_notes?.length ?? 0) > 0,
      Boolean(this.state.score),
    ];

    const reducedMotion = prefersReducedMotion();
    const sweepIdx =
      this.state.isPlaying && !reducedMotion
        ? (this.animTimeSec * 1.4) % pillCount
        : -10;

    let sx = r.x + innerPad;
    for (let i = 0; i < pillCount; i++) {
      const pw = Math.max(40, rawPillWidths[i] * scale);
      const dist = this.state.isPlaying
        ? Math.min(
            Math.abs(sweepIdx - i),
            Math.abs(sweepIdx - (i + pillCount)),
          )
        : 99;
      const pulse = this.state.isPlaying ? clamp(1 - dist / 1.15, 0, 1) : 0;
      const ready = stageActive[i];

      roundRectPath(ctx, sx, pillY, pw, pillH, 5);
      ctx.fillStyle =
        pulse > 0.05
          ? `rgba(110, 232, 202, ${(0.08 + pulse * 0.12).toFixed(3)})`
          : ready
            ? 'rgba(237, 237, 240, 0.05)'
            : 'rgba(237, 237, 240, 0.025)';
      ctx.fill();
      ctx.strokeStyle =
        pulse > 0.05
          ? `rgba(110, 232, 202, ${(0.34 + pulse * 0.48).toFixed(3)})`
          : ready
            ? 'rgba(110, 232, 202, 0.24)'
            : 'rgba(237, 237, 240, 0.1)';
      ctx.lineWidth = 1;
      ctx.stroke();

      // Status indicator dot.
      const dotX = sx + (compact ? 6.5 : 8.5);
      const dotY = pillY + pillH / 2;
      ctx.beginPath();
      ctx.arc(dotX, dotY, compact ? 2 : 2.3, 0, Math.PI * 2);
      ctx.fillStyle = this.state.isPlaying
        ? pulse > 0.25
          ? COLORS.amberBright
          : COLORS.amber
        : ready
          ? COLORS.ok
          : '#52525c';
      ctx.fill();

      // Pill label.
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillStyle =
        pulse > 0.15
          ? COLORS.paper
          : ready
            ? COLORS.text
            : COLORS.textMuted;
      const maxTextW = Math.max(12, pw - (compact ? 14 : 18));
      const drawn = truncateText(ctx, labels[i], maxTextW);
      ctx.fillText(drawn, dotX + (compact ? 4.5 : 6), dotY + 0.5);

      sx += pw;

      // Connector arrow + animated pulse between pills.
      if (i < pillCount - 1) {
        const aw = arrowW * scale;
        const ax0 = sx + 2;
        const ax1 = sx + aw - 2;
        const ay = pillY + pillH / 2;

        ctx.strokeStyle = this.state.isPlaying
          ? 'rgba(110, 232, 202, 0.35)'
          : 'rgba(237, 237, 240, 0.16)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(ax0, ay);
        ctx.lineTo(ax1, ay);
        ctx.stroke();

        // Arrowhead.
        if (aw >= 7) {
          ctx.beginPath();
          ctx.moveTo(ax1 - 2.8, ay - 2.2);
          ctx.lineTo(ax1 + 0.3, ay);
          ctx.lineTo(ax1 - 2.8, ay + 2.2);
          ctx.stroke();
        }

        // Animated data-flow pulse travelling along connector (honors reduced motion).
        if (this.state.isPlaying && !reducedMotion && aw >= 6) {
          const p = (this.animTimeSec * 1.1 + i * 0.22) % 1;
          const px = ax0 + (ax1 - ax0) * p;
          const grad = ctx.createRadialGradient(px, ay, 0, px, ay, 4.5);
          grad.addColorStop(0, 'rgba(244, 238, 225, 0.95)');
          grad.addColorStop(0.45, 'rgba(110, 232, 202, 0.8)');
          grad.addColorStop(1, 'rgba(110, 232, 202, 0)');
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(px, ay, 4.5, 0, Math.PI * 2);
          ctx.fill();
        }

        sx += aw;
      }
    }

    ctx.restore();
  }

  private drawPanelFrame(
    ctx: CanvasRenderingContext2D,
    r: Rect,
    title: string,
    shortTitle: string,
    rightText: string,
    rightAccent = false,
  ): Rect {
    const grad = ctx.createLinearGradient(r.x, r.y, r.x, r.y + r.h);
    grad.addColorStop(0, COLORS.panelTop);
    grad.addColorStop(1, COLORS.panelBottom);
    roundRectPath(ctx, r.x, r.y, r.w, r.h, 7);
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.strokeStyle = this.state.isPlaying
      ? 'rgba(110, 232, 202, 0.2)'
      : COLORS.panelBorder;
    ctx.lineWidth = 1;
    ctx.stroke();

    const compact = r.w < 340;
    const headerH = r.h < 130 ? 22 : 26;
    const padX = compact ? 8 : 11;

    // Header separator hairline.
    ctx.strokeStyle = COLORS.hairline;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(r.x + padX, r.y + headerH + 0.5);
    ctx.lineTo(r.x + r.w - padX, r.y + headerH + 0.5);
    ctx.stroke();

    // Small amber corner accent bar.
    ctx.fillStyle = this.state.isPlaying ? COLORS.amber : 'rgba(110, 232, 202, 0.52)';
    ctx.fillRect(r.x + padX, r.y + (headerH - 9) / 2, 2.5, 9);

    ctx.font = `600 ${compact ? 9.5 : 10}px ${FONT_SANS}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';

    const label = compact ? shortTitle : title;
    const rightSpace = rightText ? Math.min(r.w * 0.48, 175) : 0;
    const maxTitleW = Math.max(40, r.w - padX * 2 - 12 - rightSpace);
    ctx.fillStyle = COLORS.text;
    ctx.fillText(
      truncateText(ctx, label, maxTitleW),
      r.x + padX + 7,
      r.y + headerH / 2 + 0.5,
    );

    if (rightText) {
      ctx.font = `500 ${compact ? 9 : 9.5}px ${FONT_MONO}`;
      ctx.textAlign = 'right';
      ctx.fillStyle = rightAccent ? COLORS.amberBright : COLORS.textMuted;
      ctx.fillText(
        truncateText(ctx, rightText, Math.max(24, r.w * 0.46)),
        r.x + r.w - padX,
        r.y + headerH / 2 + 0.5,
      );
    }

    return {
      x: r.x + padX,
      y: r.y + headerH + 6,
      w: Math.max(20, r.w - padX * 2),
      h: Math.max(20, r.h - headerH - 12),
    };
  }

  private drawHannPanel(
    ctx: CanvasRenderingContext2D,
    r: Rect,
    hasData: boolean,
  ): void {
    const rightText =
      r.w >= 340 ? 'w[n] = ½(1−cos(2πn/N))' : r.w >= 260 ? '½(1−cos 2πn/N)' : '';
    const inner = this.drawPanelFrame(
      ctx,
      r,
      '1 · HANN WINDOW × AUDIO FRAME',
      '1 · HANN × FRAME',
      rightText,
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, inner.h);
    ctx.clip();

    const legendH = inner.h >= 72 ? 15 : 0;
    const plotH = Math.max(24, inner.h - legendH);
    const midY = inner.y + plotH / 2;
    const amp = plotH * 0.42;
    const x0 = inner.x;
    const pw = inner.w;
    const n = WAVE_SAMPLES;

    // Subtle shaded edge zones highlighting attenuation against spectral leakage.
    const wingW = pw * 0.16;
    const leftGrad = ctx.createLinearGradient(x0, 0, x0 + wingW, 0);
    leftGrad.addColorStop(0, 'rgba(10, 10, 12, 0.55)');
    leftGrad.addColorStop(1, 'rgba(10, 10, 12, 0)');
    ctx.fillStyle = leftGrad;
    ctx.fillRect(x0, inner.y, wingW, plotH);

    const rightGrad = ctx.createLinearGradient(x0 + pw, 0, x0 + pw - wingW, 0);
    rightGrad.addColorStop(0, 'rgba(10, 10, 12, 0.55)');
    rightGrad.addColorStop(1, 'rgba(10, 10, 12, 0)');
    ctx.fillStyle = rightGrad;
    ctx.fillRect(x0 + pw - wingW, inner.y, wingW, plotH);

    // Horizontal grid guides.
    ctx.strokeStyle = COLORS.hairlineSoft;
    ctx.lineWidth = 1;
    for (const frac of [-1, -0.5, 0.5, 1]) {
      const gy = Math.round(midY - frac * amp) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x0, gy);
      ctx.lineTo(x0 + pw, gy);
      ctx.stroke();
    }
    ctx.strokeStyle = COLORS.hairlineStrong;
    ctx.beginPath();
    ctx.moveTo(x0, Math.round(midY) + 0.5);
    ctx.lineTo(x0 + pw, Math.round(midY) + 0.5);
    ctx.stroke();

    // Soft translucent body inside Hann envelope.
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = x0 + (i / (n - 1)) * pw;
      const y = midY - this.hannCurve[i] * amp;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let i = n - 1; i >= 0; i--) {
      const x = x0 + (i / (n - 1)) * pw;
      const y = midY + this.hannCurve[i] * amp;
      ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(110, 232, 202, 0.045)';
    ctx.fill();

    // Raw unwindowed waveform x[n] (or faint educational reference wave in empty state).
    const wave = this.waveSmooth;
    if (hasData && this.hasLiveWave) {
      ctx.strokeStyle = 'rgba(244, 238, 225, 0.30)';
      ctx.lineWidth = 1.1;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = x0 + (i / (n - 1)) * pw;
        const y = midY - wave[i] * amp;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Glowing tapered windowed waveform x[n] * w[n].
      ctx.save();
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = x0 + (i / (n - 1)) * pw;
        const y = midY - wave[i] * this.hannCurve[i] * amp;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = 'rgba(110, 232, 202, 0.34)';
      ctx.lineWidth = 4.2;
      ctx.lineJoin = 'round';
      ctx.stroke();

      ctx.strokeStyle = COLORS.paper;
      ctx.lineWidth = 1.65;
      ctx.stroke();
      ctx.restore();

      // Pin endpoints at zero to visually reinforce leakage reduction.
      ctx.fillStyle = COLORS.amberBright;
      ctx.beginPath();
      ctx.arc(x0 + 1.5, midY, 2.3, 0, Math.PI * 2);
      ctx.arc(x0 + pw - 1.5, midY, 2.3, 0, Math.PI * 2);
      ctx.fill();
    } else {
      // Quiet preview silhouette sine wave.
      ctx.strokeStyle = 'rgba(244, 238, 225, 0.14)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const t = i / (n - 1);
        const s = Math.sin(t * Math.PI * 8) * 0.65 * this.hannCurve[i];
        const x = x0 + t * pw;
        const y = midY - s * amp;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // Dashed amber Hann envelope (+w[n] primary, -w[n] mirror).
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = 'rgba(110, 232, 202, 0.88)';
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = x0 + (i / (n - 1)) * pw;
      const y = midY - this.hannCurve[i] * amp;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.strokeStyle = 'rgba(110, 232, 202, 0.48)';
    ctx.lineWidth = 1.05;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = x0 + (i / (n - 1)) * pw;
      const y = midY + this.hannCurve[i] * amp;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();

    // Mini axis markers for edges.
    if (pw >= 220) {
      ctx.font = `500 8.5px ${FONT_MONO}`;
      ctx.fillStyle = COLORS.textMuted;
      ctx.textBaseline = 'top';
      ctx.textAlign = 'left';
      ctx.fillText('n=0', x0 + 2, inner.y + 1);
      ctx.textAlign = 'right';
      ctx.fillText('→ 0', x0 + pw - 2, inner.y + 1);
    }

    // Compact legend row at bottom.
    if (legendH > 0) {
      const ly = inner.y + plotH + legendH / 2 + 1;
      const compactLegend = pw < 310;
      const items = [
        {
          color: 'rgba(244, 238, 225, 0.42)',
          dash: false,
          text: 'Raw x[n]',
        },
        {
          color: COLORS.amber,
          dash: true,
          text: 'Hann w[n]',
        },
        {
          color: COLORS.paper,
          dash: false,
          text: compactLegend ? 'x·w' : 'Tapered x[n]·w[n]',
        },
      ];
      ctx.font = `500 9px ${FONT_MONO}`;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
      let lx = x0;
      for (const it of items) {
        ctx.save();
        if (it.dash) ctx.setLineDash([3, 2]);
        ctx.strokeStyle = it.color;
        ctx.lineWidth = it.color === COLORS.paper ? 1.8 : 1.25;
        ctx.beginPath();
        ctx.moveTo(lx, ly);
        ctx.lineTo(lx + 11, ly);
        ctx.stroke();
        ctx.restore();
        ctx.fillStyle = COLORS.textMuted;
        ctx.fillText(it.text, lx + 14, ly + 0.5);
        lx += 14 + ctx.measureText(it.text).width + (compactLegend ? 10 : 14);
      }
      if (pw >= 330) {
        ctx.textAlign = 'right';
        ctx.fillStyle = 'rgba(110, 232, 202, 0.72)';
        ctx.fillText('Edges tapered → less leakage', x0 + pw, ly + 0.5);
      }
    }

    ctx.restore();
  }

  private drawFftPanel(
    ctx: CanvasRenderingContext2D,
    r: Rect,
    hasData: boolean,
  ): void {
    const inner = this.drawPanelFrame(
      ctx,
      r,
      '2 · FFT MAGNITUDE SPECTRUM',
      '2 · FFT SPECTRUM',
      this.peakFreqLabel || '40 Hz → 8 kHz',
      Boolean(this.peakFreqLabel),
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, inner.h);
    ctx.clip();

    const leftGutter = inner.w >= 260 ? 28 : 2;
    const axisH = 14;
    const bandLabelH = 13;
    const plotX = inner.x + leftGutter;
    const plotW = Math.max(40, inner.w - leftGutter);
    const plotY = inner.y + bandLabelH;
    const plotH = Math.max(28, inner.h - bandLabelH - axisH);
    const compact = inner.w < 330;

    // Draw musical band zones behind bars.
    ctx.font = `500 ${compact ? 8 : 8.5}px ${FONT_SANS}`;
    ctx.textBaseline = 'middle';
    for (const band of BAND_ZONES) {
      const bx0 = plotX + hzToSpecNorm(band.minHz) * plotW;
      const bx1 = plotX + hzToSpecNorm(band.maxHz) * plotW;
      const bw = Math.max(1, bx1 - bx0);
      ctx.fillStyle = band.tint;
      ctx.fillRect(bx0, plotY, bw, plotH);

      ctx.strokeStyle = band.stroke;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Math.round(bx0) + 0.5, plotY);
      ctx.lineTo(Math.round(bx0) + 0.5, plotY + plotH);
      ctx.stroke();

      const lbl = compact ? band.shortLabel : band.label;
      ctx.textAlign = 'center';
      ctx.fillStyle = COLORS.textMuted;
      ctx.fillText(truncateText(ctx, lbl, bw - 4), bx0 + bw / 2, inner.y + bandLabelH / 2);
    }

    // Horizontal dB reference lines aligned to -96..0 dB.
    const dbLines = [-24, -48, -72];
    ctx.font = `500 8px ${FONT_MONO}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    for (const db of dbLines) {
      const ny = dbToNorm(db);
      const y = Math.round(plotY + plotH * (1 - ny)) + 0.5;
      ctx.strokeStyle = COLORS.hairlineSoft;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(plotX, y);
      ctx.lineTo(plotX + plotW, y);
      ctx.stroke();
      if (leftGutter >= 24) {
        ctx.fillStyle = 'rgba(136, 136, 148, 0.72)';
        ctx.fillText(`${db}`, plotX - 4, y);
      }
    }

    // Baseline rule.
    ctx.strokeStyle = COLORS.hairlineStrong;
    ctx.beginPath();
    ctx.moveTo(plotX, Math.round(plotY + plotH) + 0.5);
    ctx.lineTo(plotX + plotW, Math.round(plotY + plotH) + 0.5);
    ctx.stroke();

    // Crisp filled + outlined frequency bars.
    const barCount = clamp(Math.floor(plotW / 5.5), 32, MAX_FFT_BARS);
    const slotW = plotW / barCount;
    const barW = Math.max(2, slotW - 1.4);

    if (hasData && this.hasSpectrum) {
      const barGrad = ctx.createLinearGradient(0, plotY, 0, plotY + plotH);
      barGrad.addColorStop(0, 'rgba(244, 238, 225, 0.92)');
      barGrad.addColorStop(0.28, 'rgba(110, 232, 202, 0.88)');
      barGrad.addColorStop(0.75, 'rgba(201, 129, 76, 0.62)');
      barGrad.addColorStop(1, 'rgba(201, 129, 76, 0.22)');

      let peakBarX = -1;
      let peakBarY = plotY + plotH;
      let peakBarVal = 0;

      for (let i = 0; i < barCount; i++) {
        const srcPos = (i / (barCount - 1)) * (MAX_FFT_BARS - 1);
        const s0 = Math.floor(srcPos);
        const s1 = Math.min(MAX_FFT_BARS - 1, s0 + 1);
        const t = srcPos - s0;
        const val = clamp(
          this.fftSmooth[s0] + (this.fftSmooth[s1] - this.fftSmooth[s0]) * t,
          0,
          1,
        );
        const pk = clamp(
          this.fftPeak[s0] + (this.fftPeak[s1] - this.fftPeak[s0]) * t,
          0,
          1,
        );
        const bh = Math.max(1, val * plotH);
        const bx = plotX + i * slotW + 0.7;
        const by = plotY + plotH - bh;

        ctx.fillStyle = barGrad;
        ctx.fillRect(bx, by, barW, bh);

        ctx.strokeStyle = 'rgba(242, 198, 109, 0.42)';
        ctx.lineWidth = 0.7;
        ctx.strokeRect(bx + 0.35, by + 0.35, Math.max(0.5, barW - 0.7), Math.max(0.5, bh - 0.7));

        // Peak-hold cap tick.
        if (pk > 0.04) {
          const py = plotY + plotH - pk * plotH;
          ctx.fillStyle = 'rgba(244, 238, 225, 0.72)';
          ctx.fillRect(bx, py - 1, barW, 1.3);
        }

        if (val > peakBarVal) {
          peakBarVal = val;
          peakBarX = bx + barW / 2;
          peakBarY = by;
        }
      }

      // Highlight strongest peak with marker + callout pill.
      if (this.peakFreqHz >= SPEC_MIN_DISP_HZ && this.peakFreqHz <= SPEC_MAX_DISP_HZ) {
        const px = plotX + hzToSpecNorm(this.peakFreqHz) * plotW;
        const py = clamp(
          this.peakFreqDb > SPEC_DB_FLOOR
            ? plotY + plotH * (1 - dbToNorm(this.peakFreqDb))
            : peakBarY,
          plotY + 6,
          plotY + plotH - 4,
        );

        ctx.save();
        ctx.setLineDash([2, 2]);
        ctx.strokeStyle = 'rgba(244, 238, 225, 0.38)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px, plotY);
        ctx.lineTo(px, plotY + plotH);
        ctx.stroke();
        ctx.restore();

        // Glowing bead at peak.
        const g = ctx.createRadialGradient(px, py, 0, px, py, 7);
        g.addColorStop(0, 'rgba(244, 238, 225, 0.95)');
        g.addColorStop(0.45, 'rgba(110, 232, 202, 0.7)');
        g.addColorStop(1, 'rgba(110, 232, 202, 0)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(px, py, 7, 0, Math.PI * 2);
        ctx.fill();

        if (this.peakFreqLabel && peakBarX >= 0) {
          ctx.font = `600 9px ${FONT_MONO}`;
          const tw = ctx.measureText(this.peakFreqLabel).width + 9;
          const th = 14;
          const tagX = clamp(px - tw / 2, plotX + 2, plotX + plotW - tw - 2);
          const tagY = clamp(py - th - 6, plotY + 2, plotY + plotH - th - 2);
          roundRectPath(ctx, tagX, tagY, tw, th, 3.5);
          ctx.fillStyle = 'rgba(20, 20, 22, 0.9)';
          ctx.fill();
          ctx.strokeStyle = 'rgba(110, 232, 202, 0.65)';
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.fillStyle = COLORS.paper;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(this.peakFreqLabel, tagX + tw / 2, tagY + th / 2 + 0.5);
        }
      }
    } else {
      // Idle outline grid silhouette.
      for (let i = 0; i < barCount; i++) {
        const bx = plotX + i * slotW + 0.7;
        const h = 4 + 10 * Math.pow(Math.sin((i / barCount) * Math.PI), 2);
        ctx.fillStyle = 'rgba(237, 237, 240, 0.04)';
        ctx.fillRect(bx, plotY + plotH - h, barW, h);
      }
    }

    // Bottom logarithmic frequency axis ticks.
    const ticks = compact
      ? [
          { hz: 40, label: '40' },
          { hz: 250, label: '250' },
          { hz: 1000, label: '1k' },
          { hz: 3500, label: '3.5k' },
          { hz: 8000, label: '8k' },
        ]
      : [
          { hz: 40, label: '40 Hz' },
          { hz: 100, label: '100' },
          { hz: 250, label: '250' },
          { hz: 1000, label: '1k' },
          { hz: 2500, label: '2.5k' },
          { hz: 8000, label: '8k' },
        ];
    ctx.font = `500 8.5px ${FONT_MONO}`;
    ctx.textBaseline = 'top';
    ctx.fillStyle = COLORS.textMuted;
    for (let i = 0; i < ticks.length; i++) {
      const tx = plotX + hzToSpecNorm(ticks[i].hz) * plotW;
      ctx.textAlign =
        i === 0 ? 'left' : i === ticks.length - 1 ? 'right' : 'center';
      ctx.fillText(ticks[i].label, tx, plotY + plotH + 3);
    }

    ctx.restore();
  }

  private drawStemsPanel(
    ctx: CanvasRenderingContext2D,
    r: Rect,
    hasData: boolean,
  ): void {
    const sepTag = compactModelLabel(this.state.separatorName, 'Separator');
    const inner = this.drawPanelFrame(
      ctx,
      r,
      '3 · STEM SEPARATION & MASKING',
      '3 · STEMS & MASKING',
      sepTag,
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, inner.h);
    ctx.clip();

    const compact = inner.w < 320;
    const tightY = inner.h < 105;

    // --- Section A: H / P / N stacked horizontal energy bar ---
    const hVal = hasData && this.hasDecomp ? Math.max(0, this.hpnSmooth[0]) : 0;
    const pVal = hasData && this.hasDecomp ? Math.max(0, this.hpnSmooth[1]) : 0;
    const nVal = hasData && this.hasDecomp ? Math.max(0, this.hpnSmooth[2]) : 0;
    const hpnSum = hVal + pVal + nVal;
    const hNorm = hpnSum > 1e-4 ? hVal / hpnSum : 0;
    const pNorm = hpnSum > 1e-4 ? pVal / hpnSum : 0;
    const nNorm = hpnSum > 1e-4 ? nVal / hpnSum : 0;
    const hPct = Math.round(hNorm * 100);
    const pPct = Math.round(pNorm * 100);
    const nPct = hpnSum > 1e-4 ? Math.max(0, 100 - hPct - pPct) : 0;

    const labelY = inner.y + 5;
    ctx.font = `500 ${compact ? 8.5 : 9}px ${FONT_MONO}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';

    const hpnItems = [
      { label: compact ? 'H' : 'Harmonic', pct: hPct, color: COLORS.amber },
      { label: compact ? 'P' : 'Percussive', pct: pPct, color: COLORS.coral },
      { label: compact ? 'N' : 'Noise', pct: nPct, color: COLORS.noise },
    ];
    let lx = inner.x;
    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, 13);
    ctx.clip();
    for (const item of hpnItems) {
      if (lx + 16 > inner.x + inner.w) break;
      ctx.fillStyle = item.color;
      ctx.beginPath();
      ctx.arc(lx + 3, labelY, 2.6, 0, Math.PI * 2);
      ctx.fill();
      const txt =
        hasData && this.hasDecomp ? `${item.label} ${item.pct}%` : `${item.label} —`;
      ctx.fillStyle = COLORS.textSec;
      const avail = inner.x + inner.w - (lx + 8.5);
      ctx.fillText(truncateText(ctx, txt, avail), lx + 8.5, labelY + 0.5);
      lx += 8.5 + ctx.measureText(txt).width + (compact ? 9 : 13);
    }
    ctx.restore();

    const barY = inner.y + (tightY ? 13 : 15);
    const barH = tightY ? 8 : 10;
    roundRectPath(ctx, inner.x, barY, inner.w, barH, 3.5);
    ctx.fillStyle = 'rgba(237, 237, 240, 0.055)';
    ctx.fill();

    if (hasData && this.hasDecomp && hpnSum > 1e-4) {
      ctx.save();
      roundRectPath(ctx, inner.x, barY, inner.w, barH, 3.5);
      ctx.clip();
      const hw = inner.w * hNorm;
      const pw = inner.w * pNorm;
      const nw = Math.max(0, inner.w * nNorm);

      ctx.fillStyle = COLORS.amber;
      ctx.fillRect(inner.x, barY, hw, barH);
      ctx.fillStyle = COLORS.coral;
      ctx.fillRect(inner.x + hw, barY, pw, barH);
      ctx.fillStyle = COLORS.noise;
      ctx.fillRect(inner.x + hw + pw, barY, nw, barH);

      // Subtle glossy highlight along top edge of stacked bar.
      ctx.fillStyle = 'rgba(255, 255, 255, 0.14)';
      ctx.fillRect(inner.x, barY, inner.w, 2);

      // Crisp dividers.
      ctx.fillStyle = '#151518';
      if (hw > 2 && pw > 2) ctx.fillRect(inner.x + hw - 0.5, barY, 1.2, barH);
      if (pw > 2 && nw > 2) ctx.fillRect(inner.x + hw + pw - 0.5, barY, 1.2, barH);
      ctx.restore();
    }

    // --- Section B: Per-stem energy bars ---
    const stemsTop = barY + barH + (tightY ? 7 : 10);
    const availH = Math.max(48, inner.y + inner.h - stemsTop);
    const rowStep = availH / CANONICAL_STEMS.length;
    const meterH = clamp(rowStep * 0.56, 5, 11);
    const nameW = compact ? 44 : 52;
    const valueW = compact ? 64 : 74;
    const trackX = inner.x + nameW + 4;
    const trackW = Math.max(40, inner.w - nameW - valueW - 8);

    const stemMetrics = this.state.snapshot?.decomposition?.stems ?? [];

    for (let i = 0; i < CANONICAL_STEMS.length; i++) {
      const stem = CANONICAL_STEMS[i];
      const ry = stemsTop + i * rowStep + rowStep / 2;
      const presence = this.isStemPresent(stem.key);
      const metric = stemMetrics.find(
        (m) => m.name.toLowerCase() === stem.key,
      );
      const isFourStemAlias =
        presence === undefined &&
        (stem.key === 'guitar' || stem.key === 'piano') &&
        ((this.state.stemPresence && Object.keys(this.state.stemPresence).length > 0) ||
          /4[\s_-]?stem|htdemucs(?!_6s)/i.test(this.state.separatorName || ''));
      const absent = presence === false || metric?.detected === false;
      const ratio = absent || isFourStemAlias ? 0 : clamp(this.stemSmooth[i], 0, 1);

      ctx.save();
      if (absent || isFourStemAlias) {
        ctx.globalAlpha = 1;
      }

      // Stem color dot + label.
      ctx.fillStyle = absent || isFourStemAlias ? '#5a5a66' : stem.color;
      ctx.beginPath();
      ctx.arc(inner.x + 3.5, ry, 2.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.font = `500 ${compact ? 9 : 9.5}px ${FONT_SANS}`;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
      ctx.fillStyle = absent || isFourStemAlias ? COLORS.textMuted : COLORS.text;
      ctx.fillText(stem.label, inner.x + 9, ry + 0.5);

      // Bar track.
      const ty = ry - meterH / 2;
      roundRectPath(ctx, trackX, ty, trackW, meterH, 2.5);
      ctx.fillStyle =
        absent || isFourStemAlias
          ? 'rgba(244, 238, 225, 0.02)'
          : 'rgba(244, 238, 225, 0.055)';
      ctx.fill();
      if (absent || isFourStemAlias) {
        ctx.save();
        ctx.setLineDash([2.5, 2.5]);
        ctx.strokeStyle = 'rgba(244, 238, 225, 0.14)';
        ctx.lineWidth = 0.8;
        ctx.stroke();
        ctx.restore();
      } else if (hasData && this.hasDecomp && ratio > 0.006) {
        const fw = Math.max(3, trackW * ratio);
        const grad = ctx.createLinearGradient(trackX, 0, trackX + fw, 0);
        grad.addColorStop(0, hexWithAlpha(stem.color, 0.42));
        grad.addColorStop(1, stem.color);
        roundRectPath(ctx, trackX, ty, fw, meterH, 2.5);
        ctx.fillStyle = grad;
        ctx.fill();

        // Crisp bright leading cap.
        ctx.fillStyle = 'rgba(244, 238, 225, 0.7)';
        ctx.fillRect(trackX + fw - 1.5, ty + 1, 1.5, Math.max(2, meterH - 2));
      }

      // Right-hand status/value column.
      ctx.textAlign = 'right';
      if (absent || isFourStemAlias) {
        const tag = absent
          ? 'Not detected'
          : compact
            ? 'In Other'
            : 'In Other (4-stem)';
        ctx.font = `500 ${compact ? 7.5 : 8.2}px ${FONT_MONO}`;
        const tw = Math.min(valueW + 18, ctx.measureText(tag).width + 8);
        const th = Math.min(13, rowStep - 1);
        const tx = inner.x + inner.w - tw;
        roundRectPath(ctx, tx, ry - th / 2, tw, th, 3);
        ctx.fillStyle = 'rgba(244, 238, 225, 0.06)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(244, 238, 225, 0.14)';
        ctx.lineWidth = 0.8;
        ctx.stroke();
        ctx.fillStyle = COLORS.textMuted;
        ctx.textAlign = 'center';
        ctx.fillText(truncateText(ctx, tag, tw - 4), tx + tw / 2, ry + 0.5);
      } else if (hasData && this.hasDecomp) {
        ctx.font = `500 ${compact ? 8.5 : 9}px ${FONT_MONO}`;
        const pctStr = `${Math.round(ratio * 100)}%`;
        const dbStr =
          !compact && metric && Number.isFinite(metric.db_fs) && metric.db_fs > -89
            ? ` ${metric.db_fs.toFixed(0)}dB`
            : '';
        ctx.fillStyle = ratio > 0.08 ? COLORS.textSec : COLORS.textMuted;
        ctx.fillText(pctStr + dbStr, inner.x + inner.w, ry + 0.5);
      } else {
        ctx.font = `500 8.5px ${FONT_MONO}`;
        ctx.fillStyle = COLORS.textMuted;
        ctx.fillText('—', inner.x + inner.w, ry + 0.5);
      }

      ctx.restore();
    }

    ctx.restore();
  }

  private drawHeatmapPanel(
    ctx: CanvasRenderingContext2D,
    r: Rect,
    hasData: boolean,
  ): void {
    const activeCount = (this.state.snapshot?.active_notes ?? []).filter(
      (n) => n.is_active_now,
    ).length;
    const scoreNotes = this.state.score?.notes ?? [];
    const transTag = compactModelLabel(this.state.transcriberName, 'Note Model');
    const rightText =
      activeCount > 0 ? `${transTag} · ${activeCount} on` : transTag;

    const inner = this.drawPanelFrame(
      ctx,
      r,
      '4 · NOTE & ONSET ACTIVATION',
      '4 · NOTE ACTIVATION',
      rightText,
      activeCount > 0,
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, inner.h);
    ctx.clip();

    const liveCaptureActive =
      Boolean(this.state.liveWaveform && this.state.liveWaveform.length > 0) ||
      (this.liveHistory.length > 0 &&
        !this.state.isPlaying &&
        this.lastLivePushTime > 0 &&
        performance.now() - this.lastLivePushTime < 3000);
    const useScoreNotes =
      !liveCaptureActive && scoreNotes.length > 0 && this.lastStateTimeSec >= 0;
    const nowSec = useScoreNotes
      ? this.currentDisplayTimeSec()
      : this.virtualLiveClock;
    const windowStart = nowSec - HEATMAP_WINDOW_SEC;

    // Determine visible pitch span from nearby score notes or live history.
    let minMidi = 40;
    let maxMidi = 84;
    let foundMin = 127;
    let foundMax = 0;

    if (useScoreNotes) {
      for (const n of scoreNotes) {
        if (n.end_sec < windowStart - 1 || n.start_sec > nowSec + 0.5) continue;
        if (n.midi_pitch < foundMin) foundMin = n.midi_pitch;
        if (n.midi_pitch > foundMax) foundMax = n.midi_pitch;
      }
    }
    for (const s of this.liveHistory) {
      if (s.timeSec < windowStart) continue;
      for (const p of s.pitches) {
        if (p < foundMin) foundMin = p;
        if (p > foundMax) foundMax = p;
      }
    }
    if (foundMin <= foundMax) {
      minMidi = clamp(Math.floor((foundMin - 4) / 12) * 12, 24, 60);
      maxMidi = clamp(Math.ceil((foundMax + 5) / 12) * 12, minMidi + 24, 96);
    }
    const pitchSpan = Math.max(24, maxMidi - minMidi + 1);

    const axisH = 13;
    const leftGutter = inner.w >= 260 ? 24 : 2;
    const rightGutter = inner.w >= 280 ? 32 : 10;
    const plotX = inner.x + leftGutter;
    const plotY = inner.y;
    const plotW = Math.max(48, inner.w - leftGutter - rightGutter);
    const plotH = Math.max(30, inner.h - axisH);
    const rowH = plotH / pitchSpan;
    const playheadX = plotX + plotW;

    // Piano-roll pitch row shading and octave guide lines.
    ctx.font = `500 8px ${FONT_MONO}`;
    ctx.textBaseline = 'middle';
    for (let m = minMidi; m <= maxMidi; m++) {
      const y = plotY + (maxMidi - m) * rowH;
      const pc = ((m % 12) + 12) % 12;
      if (BLACK_KEY_PCS.has(pc)) {
        ctx.fillStyle = 'rgba(0, 0, 0, 0.24)';
        ctx.fillRect(plotX, y, plotW, rowH);
      }
      if (pc === 0) {
        ctx.strokeStyle = 'rgba(237, 237, 240, 0.11)';
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        ctx.moveTo(plotX, Math.round(y + rowH) + 0.5);
        ctx.lineTo(playheadX, Math.round(y + rowH) + 0.5);
        ctx.stroke();
        if (leftGutter >= 20) {
          ctx.textAlign = 'right';
          ctx.fillStyle = COLORS.textMuted;
          ctx.fillText(midiName(m), plotX - 3, y + rowH / 2);
        }
      }
    }

    // Discrete frame-column grid hints to emphasize frame-to-note activation.
    const cols = clamp(Math.floor(plotW / 12), 14, 34);
    ctx.strokeStyle = 'rgba(237, 237, 240, 0.032)';
    ctx.lineWidth = 1;
    for (let c = 1; c < cols; c++) {
      const cx = Math.round(plotX + (c / cols) * plotW) + 0.5;
      ctx.beginPath();
      ctx.moveTo(cx, plotY);
      ctx.lineTo(cx, plotY + plotH);
      ctx.stroke();
    }

    // Subtle time tick markers.
    const timeMarks = [-4, -3, -2, -1, 0];
    ctx.font = `500 8px ${FONT_MONO}`;
    ctx.textBaseline = 'top';
    for (const offset of timeMarks) {
      if (-offset > HEATMAP_WINDOW_SEC) continue;
      const mx = playheadX + (offset / HEATMAP_WINDOW_SEC) * plotW;
      if (mx < plotX + 4) continue;
      if (offset !== 0) {
        ctx.strokeStyle = 'rgba(237, 237, 240, 0.06)';
        ctx.beginPath();
        ctx.moveTo(Math.round(mx) + 0.5, plotY);
        ctx.lineTo(Math.round(mx) + 0.5, plotY + plotH);
        ctx.stroke();
      }
      ctx.textAlign = offset === 0 ? 'right' : 'center';
      ctx.fillStyle = offset === 0 ? COLORS.amber : COLORS.textMuted;
      ctx.fillText(offset === 0 ? 'Now' : `${offset}s`, mx, plotY + plotH + 2);
    }

    // Collect currently sounding notes at right edge for playhead callouts.
    const edgeLabels: Array<{ midi: number; y: number; color: string }> = [];

    if (hasData && useScoreNotes) {
      for (const n of scoreNotes as ScoreNoteEvent[]) {
        if (n.end_sec < windowStart || n.start_sec > nowSec) continue;
        if (n.midi_pitch < minMidi || n.midi_pitch > maxMidi) continue;
        const t0 = Math.max(windowStart, n.start_sec);
        const t1 = Math.min(nowSec, n.end_sec);
        const x0 = plotX + ((t0 - windowStart) / HEATMAP_WINDOW_SEC) * plotW;
        const x1 = plotX + ((t1 - windowStart) / HEATMAP_WINDOW_SEC) * plotW;
        const nw = Math.max(2.5, x1 - x0);
        const nh = Math.max(2.6, rowH - 0.8);
        const ny = plotY + (maxMidi - n.midi_pitch) * rowH + 0.4;

        const baseColor = noteColorForInstrument(n.instrument);
        const v = n.velocity ?? 0.72;
        const normV = v > 1 ? v / 127 : v;
        const vel = clamp(normV, 0.25, 1);
        const conf = clamp(n.confidence ?? 0.85, 0.45, 1);
        const strength = vel * conf;
        const isActive = n.start_sec <= nowSec && n.end_sec >= nowSec - 0.04;

        // Sustain activation glow.
        roundRectPath(ctx, x0, ny, nw, nh, Math.min(2, nh / 2));
        ctx.fillStyle = hexWithAlpha(baseColor, 0.28 + strength * 0.62);
        ctx.fill();

        // Bright onset transient flash when note start is visible inside window.
        if (n.start_sec >= windowStart) {
          const onsetW = Math.min(nw, Math.max(3, rowH * 0.9));
          ctx.fillStyle = hexWithAlpha(COLORS.paper, 0.65 + strength * 0.3);
          ctx.fillRect(x0, ny, onsetW, nh);
        }

        if (isActive) {
          ctx.strokeStyle = COLORS.paper;
          ctx.lineWidth = 0.8;
          ctx.stroke();
          edgeLabels.push({ midi: n.midi_pitch, y: ny + nh / 2, color: baseColor });
        }
      }
    } else if (hasData && this.liveHistory.length > 0) {
      // Live scrolling cell heatmap from active_notes snapshots.
      const colDur = HEATMAP_WINDOW_SEC / cols;
      for (let sIdx = 0; sIdx < this.liveHistory.length; sIdx++) {
        const slice = this.liveHistory[sIdx];
        if (slice.timeSec < windowStart) continue;
        const prev = sIdx > 0 ? this.liveHistory[sIdx - 1] : null;
        const x =
          plotX + ((slice.timeSec - windowStart) / HEATMAP_WINDOW_SEC) * plotW;
        const cw = Math.max(2.5, (colDur / HEATMAP_WINDOW_SEC) * plotW * 0.52);

        for (const p of slice.pitches) {
          if (p < minMidi || p > maxMidi) continue;
          const isOnset = !prev || !prev.pitches.includes(p);
          const nh = Math.max(2.6, rowH - 0.8);
          const ny = plotY + (maxMidi - p) * rowH + 0.4;
          const color = p >= 64 ? COLORS.cyan : p >= 50 ? COLORS.amber : COLORS.copper;
          roundRectPath(ctx, x - cw / 2, ny, cw, nh, 1.5);
          ctx.fillStyle = isOnset
            ? hexWithAlpha(COLORS.paper, 0.92)
            : hexWithAlpha(color, 0.72);
          ctx.fill();
        }
      }
    }

    // Also pin live snapshot active_notes right on the playhead edge.
    const liveActive = (this.state.snapshot?.active_notes ?? []).filter(
      (n) => n.is_active_now && Number.isFinite(n.midi_pitch),
    );
    for (const a of liveActive) {
      const m = Math.round(a.midi_pitch);
      if (m < minMidi || m > maxMidi) continue;
      if (!edgeLabels.some((e) => e.midi === m)) {
        const ny = plotY + (maxMidi - m) * rowH + rowH / 2;
        edgeLabels.push({
          midi: m,
          y: ny,
          color: m >= 64 ? COLORS.cyan : m >= 50 ? COLORS.amber : COLORS.copper,
        });
      }
    }

    // Crisp right-edge playhead line.
    ctx.strokeStyle = COLORS.amberBright;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(playheadX, plotY);
    ctx.lineTo(playheadX, plotY + plotH);
    ctx.stroke();

    // Glowing intersection beads + compact note labels on right edge.
    edgeLabels.sort((a, b) => a.y - b.y);
    let lastLabelY = -999;
    ctx.font = `600 8.5px ${FONT_MONO}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    for (const e of edgeLabels.slice(0, 6)) {
      const glow = ctx.createRadialGradient(playheadX, e.y, 0, playheadX, e.y, 5.5);
      glow.addColorStop(0, COLORS.paper);
      glow.addColorStop(0.5, e.color);
      glow.addColorStop(1, 'rgba(110, 232, 202, 0)');
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(playheadX, e.y, 5.5, 0, Math.PI * 2);
      ctx.fill();

      if (rightGutter >= 26 && e.y - lastLabelY >= 11) {
        ctx.fillStyle = COLORS.paper;
        ctx.fillText(midiName(e.midi), playheadX + 5, clamp(e.y, plotY + 5, plotY + plotH - 5));
        lastLabelY = e.y;
      }
    }

    // Panel border baseline.
    ctx.strokeStyle = COLORS.hairlineStrong;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(plotX, Math.round(plotY + plotH) + 0.5);
    ctx.lineTo(playheadX, Math.round(plotY + plotH) + 0.5);
    ctx.stroke();

    ctx.restore();
  }

  private drawEmptyOverlay(ctx: CanvasRenderingContext2D, r: Rect): void {
    const cardW = Math.min(460, Math.max(250, r.w - 36));
    const cardH = r.w < 540 ? 64 : 58;
    const cx = r.x + (r.w - cardW) / 2;
    const cy = r.y + (r.h - cardH) / 2;

    ctx.save();
    // Gentle scrim so the clean panel silhouettes remain subtly readable behind.
    ctx.fillStyle = 'rgba(20, 20, 21, 0.32)';
    ctx.fillRect(r.x, r.y, r.w, r.h);

    roundRectPath(ctx, cx, cy, cardW, cardH, 8);
    ctx.fillStyle = 'rgba(24, 24, 28, 0.94)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(110, 232, 202, 0.36)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const msg =
      'Play a track or enable Live Mic / Tab Audio to watch FFT & model stages live';
    ctx.font = `600 ${cardW < 380 ? 11 : 12}px ${FONT_SANS}`;
    ctx.fillStyle = COLORS.paper;

    if (ctx.measureText(msg).width <= cardW - 24) {
      ctx.fillText(msg, cx + cardW / 2, cy + cardH * 0.4);
      ctx.font = `500 9.5px ${FONT_MONO}`;
      ctx.fillStyle = COLORS.textMuted;
      ctx.fillText(
        'Hann Window · Log FFT · H/P/N Stem Split · Note Onset Heatmap',
        cx + cardW / 2,
        cy + cardH * 0.72,
      );
    } else {
      ctx.fillText(
        'Play a track or enable Live Mic / Tab Audio',
        cx + cardW / 2,
        cy + cardH * 0.36,
      );
      ctx.fillStyle = COLORS.amberBright;
      ctx.font = `500 10.5px ${FONT_SANS}`;
      ctx.fillText(
        'to watch FFT & model stages live',
        cx + cardW / 2,
        cy + cardH * 0.68,
      );
    }

    ctx.restore();
  }
}

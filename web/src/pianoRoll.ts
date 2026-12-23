import { clamp, midiName } from './api';
import { tickToSec } from './scoreTiming';
import type { PitchBendPoint, ScoreData, ScoreNoteEvent, TabNote } from './types';

export type RollMode = 'all' | 'piano' | 'guitar' | 'dropd' | 'bass' | 'ukulele' | 'vocals';

export type RollInstrument =
  | 'vocals'
  | 'guitar'
  | 'dropd'
  | 'piano'
  | 'bass'
  | 'ukulele'
  | 'other';

export interface FallingTileOptions {
  onKeyClick?: (midi: number) => void;
  onSeek?: (sec: number) => void;
}

export const ROLL_COLORS: Record<RollInstrument, string> = {
  vocals: '#6ee8ca',
  guitar: '#f7b878',
  dropd: '#f7b878',
  piano: '#7fb5ff',
  bass: '#ac94ff',
  ukulele: '#9b87f5',
  other: '#7ed0f5',
};

interface TuningPreset {
  openMidi: number[];
  labels: string[];
  color: string;
}

const TUNING_PRESETS: Record<'guitar' | 'dropd' | 'bass' | 'ukulele', TuningPreset> = {
  guitar: {
    openMidi: [64, 59, 55, 50, 45, 40],
    labels: ['E', 'A', 'D', 'G', 'B', 'e'],
    color: ROLL_COLORS.guitar,
  },
  dropd: {
    openMidi: [64, 59, 55, 50, 45, 38],
    labels: ['D', 'A', 'D', 'G', 'B', 'e'],
    color: ROLL_COLORS.dropd,
  },
  bass: {
    openMidi: [43, 38, 33, 28],
    labels: ['E', 'A', 'D', 'G'],
    color: ROLL_COLORS.bass,
  },
  ukulele: {
    openMidi: [69, 64, 60, 67],
    labels: ['G', 'C', 'E', 'A'],
    color: ROLL_COLORS.ukulele,
  },
};

interface RollNote {
  midi: number;
  startSec: number;
  endSec: number;
  velocity: number;
  instrument: RollInstrument;
  isDrum: boolean;
  noteName: string;
  stringNumber?: number;
  fret?: number;
  pitchBends?: PitchBendPoint[];
}

export interface FretPosition {
  stringNumber: number;
  fret: number;
}

export interface FretVoiceNote {
  midi: number;
  startSec: number;
  endSec: number;
  stringNumber?: number;
  fret?: number;
}

export interface FretSolveContext {
  occupied?: Set<number>;
  startSec?: number;
  stringFreeAt?: number[];
  lastFret?: number | null;
  lastLane?: number | null;
}

interface ColorRgb {
  r: number;
  g: number;
  b: number;
}

interface KeyRect {
  midi: number;
  isBlack: boolean;
  x: number;
  y: number;
  w: number;
  h: number;
}

interface ActiveKeyInfo {
  color: string;
  velocity: number;
  instrument: RollInstrument;
}

const BLACK_SEMITONES = new Set([1, 3, 6, 8, 10]);
const DEFAULT_MIN_MIDI = 48;
const DEFAULT_MAX_MIDI = 84;
const MIN_CLAMP_MIDI = 21;
const MAX_CLAMP_MIDI = 108;
const PAST_WINDOW_SEC = 0.15;
const MAX_EXTRAPOLATION_SEC = 0.32;
const KEY_FLASH_MS = 280;
const EMPTY_MESSAGE = 'Load or analyze a track to watch live falling notes';

function isBlackKey(midi: number): boolean {
  return BLACK_SEMITONES.has(((midi % 12) + 12) % 12);
}

function parseColorRgb(color: string): ColorRgb {
  const c = color.trim();
  const rgbMatch = c.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i);
  if (rgbMatch) {
    return {
      r: clamp(Math.round(Number(rgbMatch[1])), 0, 255),
      g: clamp(Math.round(Number(rgbMatch[2])), 0, 255),
      b: clamp(Math.round(Number(rgbMatch[3])), 0, 255),
    };
  }
  const clean = c.startsWith('#') ? c.slice(1) : c;
  const full =
    clean.length === 3
      ? `${clean[0]}${clean[0]}${clean[1]}${clean[1]}${clean[2]}${clean[2]}`
      : clean;
  const num = parseInt(full, 16);
  if (!Number.isFinite(num)) return { r: 200, g: 190, b: 175 };
  return {
    r: (num >> 16) & 255,
    g: (num >> 8) & 255,
    b: num & 255,
  };
}

function rgba(color: string, alpha: number): string {
  const { r, g, b } = parseColorRgb(color);
  return `rgba(${r},${g},${b},${clamp(alpha, 0, 1).toFixed(3)})`;
}

function shadeHex(color: string, factor: number): string {
  const { r, g, b } = parseColorRgb(color);
  const f = Math.max(0, factor);
  const nr = Math.round(clamp(r * f, 0, 255));
  const ng = Math.round(clamp(g * f, 0, 255));
  const nb = Math.round(clamp(b * f, 0, 255));
  return `rgb(${nr},${ng},${nb})`;
}

function liftHex(color: string, amount: number): string {
  const { r, g, b } = parseColorRgb(color);
  const a = clamp(amount, 0, 1);
  const nr = Math.round(r + (255 - r) * a);
  const ng = Math.round(g + (255 - g) * a);
  const nb = Math.round(b + (255 - b) * a);
  return `rgb(${nr},${ng},${nb})`;
}

function isLightColor(color: string): boolean {
  const { r, g, b } = parseColorRgb(color);
  return (r * 0.299 + g * 0.587 + b * 0.114) / 255 > 0.62;
}

function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

interface RollTheme {
  bg: string;
  paper: string;
  fontSans: string;
  fontMono: string;
  colors: Record<RollInstrument, string>;
}

function readRollTheme(el: Element): RollTheme {
  const cs = typeof getComputedStyle === 'function' ? getComputedStyle(el) : null;
  const pick = (name: string, fallback: string) => cs?.getPropertyValue(name).trim() || fallback;
  const guitar = pick('--stem-guitar', ROLL_COLORS.guitar);
  return {
    bg: pick('--scope-bg', '#17141a'),
    paper: pick('--paper', '#f4eee1'),
    fontSans: pick('--font-sans', 'system-ui, -apple-system, sans-serif'),
    fontMono: pick('--font-mono', 'ui-monospace, Consolas, monospace'),
    colors: {
      vocals: pick('--stem-vocals', ROLL_COLORS.vocals),
      guitar,
      dropd: guitar,
      piano: pick('--stem-piano', ROLL_COLORS.piano),
      bass: pick('--stem-bass', ROLL_COLORS.bass),
      ukulele: pick('--stem-ukulele', ROLL_COLORS.ukulele),
      other: pick('--stem-other', ROLL_COLORS.other),
    },
  };
}

function modeDisplayLabel(mode: RollMode): string {
  switch (mode) {
    case 'piano': return 'piano';
    case 'guitar': return 'guitar';
    case 'dropd': return 'Drop D guitar';
    case 'bass': return 'bass';
    case 'ukulele': return 'ukulele';
    case 'vocals': return 'vocal';
    default: return 'track';
  }
}

function drawFittedText(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  maxWidth: number,
): boolean {
  if (!text || maxWidth <= 2) return false;
  if (ctx.measureText(text).width <= maxWidth) {
    ctx.fillText(text, x, y);
    return true;
  }
  return false;
}

function isDrumInstrument(raw: string | undefined): boolean {
  const s = (raw ?? '').trim().toLowerCase();
  if (!s) return false;
  return /\b(drum|drums|perc|percussion|kick|snare|hihat|hi-hat|cymbal)\b/.test(s);
}

function normalizeInstrument(raw: string | undefined): RollInstrument {
  const s = (raw ?? '').trim().toLowerCase();
  if (!s) return 'other';
  if (s === 'vocals' || s === 'vocal' || s === 'voice' || s === 'singing' || s === 'melody') {
    return 'vocals';
  }
  if (s === 'dropd' || s === 'drop_d' || s === 'drop-d' || s === 'drop d') {
    return 'dropd';
  }
  if (s.includes('guitar') || s === 'gtr' || s === 'acoustic' || s === 'electric') {
    return 'guitar';
  }
  if (s.includes('piano') || s === 'keys' || s === 'keyboard' || s === 'synth' || s === 'organ') {
    return 'piano';
  }
  if (s.includes('bass')) return 'bass';
  if (s.includes('ukulele') || s === 'uke') return 'ukulele';
  return 'other';
}

function normalizeVelocity(raw: number | undefined): number {
  if (raw === undefined || !Number.isFinite(raw)) return 0.8;
  if (raw > 1) return clamp(raw / 127, 0.2, 1);
  return clamp(raw, 0.2, 1);
}

function roundRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  radius: number,
): void {
  const r = Math.max(0, Math.min(radius, w * 0.5, h * 0.5));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function inferDefaultInstrument(score: ScoreData): RollInstrument {
  const tuning = (score.tuning_name ?? '').toLowerCase();
  if (tuning.includes('drop d') || tuning.includes('dropd')) return 'dropd';
  if (tuning.includes('bass')) return 'bass';
  if (tuning.includes('ukulele') || tuning.includes('uke')) return 'ukulele';
  if (tuning.includes('guitar')) return 'guitar';
  if (score.open_midi.length === 4 && (score.open_midi[0] ?? 64) < 52) return 'bass';
  if (score.open_midi.length === 4 && score.open_midi[3] > score.open_midi[2]) return 'ukulele';
  return 'guitar';
}

function tuningsMatch(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export function solveFretPosition(
  midi: number,
  openMidi: number[],
  capo: number,
  maxFret = 22,
  ctx?: Set<number> | FretSolveContext,
): FretPosition | null {
  const numStrings = openMidi.length;
  const occupied = ctx instanceof Set ? ctx : ctx?.occupied;
  const startSec = ctx instanceof Set ? undefined : ctx?.startSec;
  const stringFreeAt = ctx instanceof Set ? undefined : ctx?.stringFreeAt;
  const lastFret = ctx instanceof Set ? null : (ctx?.lastFret ?? null);
  const lastLane = ctx instanceof Set ? null : (ctx?.lastLane ?? null);

  let bestAbove: { stringNumber: number; fret: number; score: number } | null = null;
  let bestBelow: { stringNumber: number; fret: number; score: number } | null = null;
  for (let i = 0; i < numStrings; i++) {
    const fret = midi - openMidi[i];
    if (fret < 0 || fret > maxFret) continue;
    const stringNumber = i + 1;
    const lane = numStrings - stringNumber;

    let busyPenalty = 0;
    if (occupied?.has(stringNumber)) {
      busyPenalty = 50;
    } else if (stringFreeAt && startSec !== undefined) {
      const freeAt = stringFreeAt[i] ?? -Infinity;
      const overlap = freeAt + 0.04 - startSec;
      if (overlap > 0) {
        // Strongly steer overlapping/rapid notes onto a free string; if every
        // string is busy, prefer the one that frees up soonest.
        busyPenalty = 40 + Math.min(10, overlap * 4);
      }
    }

    const isOpen = fret === 0 || (capo > 0 && fret === capo);
    const openBonus = isOpen ? -1.5 : 0;
    // Soften high-e preference on mid/high fretted notes (frets 5-14) so
    // melodies spread naturally across B/G/D strings.
    const stringBias = fret < 5 ? i * 0.04 : 0;
    const laneCost = lastLane !== null && !isOpen ? Math.abs(lane - lastLane) * 0.12 : 0;
    const handCost =
      lastFret !== null && !isOpen
        ? (() => {
            const dist = Math.abs(fret - lastFret);
            return dist * 0.9 + (dist > 4 ? (dist - 4) * 1.4 : 0);
          })()
        : 0;

    if (capo > 0 && fret < capo) {
      const score = busyPenalty + fret * 0.35 + handCost + laneCost + stringBias;
      if (!bestBelow || score < bestBelow.score) {
        bestBelow = { stringNumber, fret, score };
      }
      continue;
    }
    const relFret = capo > 0 ? fret - capo : fret;
    const highNeckPenalty = relFret > 14 ? (relFret - 14) * 0.45 : 0;
    const baseFretCost = relFret * 0.28 + highNeckPenalty;
    const score = busyPenalty + baseFretCost + openBonus + handCost + laneCost + stringBias;
    if (!bestAbove || score < bestAbove.score) {
      bestAbove = { stringNumber, fret, score };
    }
  }
  const chosen = bestAbove ?? bestBelow;
  return chosen ? { stringNumber: chosen.stringNumber, fret: chosen.fret } : null;
}

export function assignFretPositions(
  notes: FretVoiceNote[],
  openMidi: number[],
  capo: number,
  scoreMatchesModeTuning = false,
  maxFret = 22,
): Array<FretPosition | null> {
  const numStrings = openMidi.length;
  const assignments: Array<FretPosition | null> = new Array(notes.length).fill(null);
  const stringFreeAt = new Array<number>(numStrings).fill(-Infinity);
  let lastFret: number | null = null;
  let lastLane: number | null = null;
  let lastStartSec = -Infinity;

  for (let i = 0; i < notes.length; i++) {
    const n = notes[i];
    // After a long pause with all strings free, allow a fresh hand position.
    if (n.startSec - lastStartSec > 2.0 && stringFreeAt.every((t) => n.startSec >= t + 0.04)) {
      lastFret = null;
    }
    lastStartSec = n.startSec;

    if (
      scoreMatchesModeTuning &&
      n.stringNumber !== undefined &&
      n.fret !== undefined &&
      n.stringNumber >= 1 &&
      n.stringNumber <= numStrings &&
      (capo === 0 || n.fret >= capo)
    ) {
      const sIdx = n.stringNumber - 1;
      const collides = n.startSec < stringFreeAt[sIdx] + 0.04;
      if (!collides) {
        assignments[i] = { stringNumber: n.stringNumber, fret: n.fret };
        stringFreeAt[sIdx] = Math.max(stringFreeAt[sIdx], n.endSec);
        if (n.fret > 0 && (capo === 0 || n.fret > capo)) {
          lastFret = n.fret;
        }
        lastLane = numStrings - n.stringNumber;
        continue;
      }
    }

    const solved = solveFretPosition(n.midi, openMidi, capo, maxFret, {
      startSec: n.startSec,
      stringFreeAt,
      lastFret,
      lastLane,
    });
    if (solved) {
      const sIdx = solved.stringNumber - 1;
      assignments[i] = solved;
      stringFreeAt[sIdx] = Math.max(stringFreeAt[sIdx], n.endSec);
      if (solved.fret > 0 && (capo === 0 || solved.fret > capo)) {
        lastFret = solved.fret;
      }
      lastLane = numStrings - solved.stringNumber;
    } else if (
      scoreMatchesModeTuning &&
      n.stringNumber !== undefined &&
      n.fret !== undefined &&
      n.stringNumber >= 1 &&
      n.stringNumber <= numStrings
    ) {
      const sIdx = n.stringNumber - 1;
      assignments[i] = { stringNumber: n.stringNumber, fret: n.fret };
      stringFreeAt[sIdx] = Math.max(stringFreeAt[sIdx], n.endSec);
      if (n.fret > 0 && (capo === 0 || n.fret > capo)) {
        lastFret = n.fret;
      }
      lastLane = numStrings - n.stringNumber;
    }
  }
  return assignments;
}

function bendAtProgress(
  bends: PitchBendPoint[],
  progress: number,
  startSec: number,
  endSec: number,
): number {
  if (bends.length === 0) return 0;
  if (bends.length === 1) return Number(bends[0].cents) || 0;
  const hasTimes =
    bends[0].time_sec !== undefined && bends[bends.length - 1].time_sec !== undefined;
  const durationSec = Math.max(0.01, endSec - startSec);
  if (hasTimes) {
    const targetTime = startSec + clamp(progress, 0, 1) * durationSec;
    const firstTime = bends[0].time_sec as number;
    if (targetTime <= firstTime) return Number(bends[0].cents) || 0;
    for (let i = 1; i < bends.length; i++) {
      const t0 = bends[i - 1].time_sec ?? firstTime;
      const t1 = bends[i].time_sec ?? t0;
      if (targetTime <= t1) {
        const span = Math.max(1e-6, t1 - t0);
        const k = clamp((targetTime - t0) / span, 0, 1);
        const c0 = Number(bends[i - 1].cents) || 0;
        const c1 = Number(bends[i].cents) || 0;
        return c0 + (c1 - c0) * k;
      }
    }
    return Number(bends[bends.length - 1].cents) || 0;
  }
  const f = clamp(progress, 0, 1) * (bends.length - 1);
  const i0 = Math.floor(f);
  const i1 = Math.min(bends.length - 1, i0 + 1);
  const k = f - i0;
  const c0 = Number(bends[i0].cents) || 0;
  const c1 = Number(bends[i1].cents) || 0;
  return c0 + (c1 - c0) * k;
}

function hasSignificantBend(bends: PitchBendPoint[] | undefined): boolean {
  if (!bends || bends.length === 0) return false;
  for (let i = 0; i < bends.length; i++) {
    if (Math.abs(Number(bends[i].cents) || 0) >= 15) return true;
  }
  return false;
}

export class FallingTileVisualizer {
  private readonly canvas: HTMLCanvasElement;
  private readonly opts: FallingTileOptions;
  private score: ScoreData | null = null;
  private mode: RollMode = 'all';
  private arrangeMode = false;
  private capo = 0;
  private lookAheadSec = 3.2;
  private liveMidi: number | null = null;

  private allNotes: RollNote[] = [];
  private activeNotes: RollNote[] = [];
  private fretAssignments: Array<{ stringNumber: number; fret: number } | null> = [];
  private hasPianoNotes = false;
  private prefixMaxEnd = new Float64Array(0);
  private minMidi = DEFAULT_MIN_MIDI;
  private maxMidi = DEFAULT_MAX_MIDI;
  private keyRects: KeyRect[] = [];
  private keyFlashUntil = new Map<number, number>();
  private scoreMatchesModeTuning = false;
  private theme: RollTheme;

  private width = 640;
  private height = 320;
  private ctx: CanvasRenderingContext2D | null = null;

  private anchorSec = 0;
  private anchorNowMs = 0;
  private isPlaying = false;
  private rafId: number | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private destroyed = false;

  private readonly onWindowResizeBound: () => void;
  private readonly onPointerDownBound: (ev: PointerEvent) => void;
  private readonly onPointerMoveBound: (ev: PointerEvent) => void;

  constructor(canvas: HTMLCanvasElement, opts: FallingTileOptions = {}) {
    this.canvas = canvas;
    this.opts = opts;
    this.ctx = canvas.getContext('2d');
    this.theme = readRollTheme(canvas);
    this.anchorNowMs = performance.now();

    this.onWindowResizeBound = () => this.resize();
    this.onPointerDownBound = (ev) => this.handlePointerDown(ev);
    this.onPointerMoveBound = (ev) => this.handlePointerMove(ev);

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.resize());
      this.resizeObserver.observe(this.canvas);
    }
    window.addEventListener('resize', this.onWindowResizeBound);
    this.canvas.addEventListener('pointerdown', this.onPointerDownBound);
    this.canvas.addEventListener('pointermove', this.onPointerMoveBound);

    this.resize();
  }

  setScore(score: ScoreData | null): void {
    this.score = score;
    this.allNotes = score ? this.extractNotes(score) : [];
    this.rebuildActiveNotes();
    this.requestRender();
  }

  setMode(mode: RollMode, arrange?: boolean): void {
    const nextArrange = arrange !== undefined ? Boolean(arrange) : this.arrangeMode;
    if (this.mode === mode && this.arrangeMode === nextArrange) return;
    this.mode = mode;
    this.arrangeMode = nextArrange;
    this.rebuildActiveNotes();
    this.requestRender();
  }

  setArrangeMode(enabled: boolean): void {
    const next = Boolean(enabled);
    if (this.arrangeMode === next) return;
    this.arrangeMode = next;
    this.rebuildActiveNotes();
    this.requestRender();
  }

  setCapo(capo: number): void {
    const next = Math.max(0, Math.min(12, Math.round(Number(capo) || 0)));
    if (this.capo === next) return;
    this.capo = next;
    this.rebuildFretAssignments();
    this.requestRender();
  }

  setLookAheadSec(sec: number): void {
    const next = clamp(Number(sec) || 3.2, 1.0, 10.0);
    if (Math.abs(this.lookAheadSec - next) < 1e-4) return;
    this.lookAheadSec = next;
    this.requestRender();
  }

  setTime(sec: number, isPlaying = false): void {
    this.anchorSec = Math.max(0, Number(sec) || 0);
    this.anchorNowMs = performance.now();
    this.isPlaying = Boolean(isPlaying);
    if (this.isPlaying) {
      this.ensureLoop();
    } else {
      this.requestRender();
    }
  }

  setLiveMidi(midi: number | null): void {
    const next =
      midi !== null && Number.isFinite(midi)
        ? clamp(Math.round(midi), MIN_CLAMP_MIDI, MAX_CLAMP_MIDI)
        : null;
    if (this.liveMidi === next) return;
    this.liveMidi = next;
    this.requestRender();
  }

  resize(): void {
    if (this.destroyed) return;
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(180, Math.round(rect.width || this.canvas.clientWidth || 640));
    const h = Math.max(160, Math.round(rect.height || this.canvas.clientHeight || 320));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const pw = Math.round(w * dpr);
    const ph = Math.round(h * dpr);

    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw;
      this.canvas.height = ph;
    }
    this.width = w;
    this.height = h;
    this.ctx = this.canvas.getContext('2d');
    this.theme = readRollTheme(this.canvas);
    if (this.ctx) {
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    this.rebuildKeyLayout();
    this.requestRender();
  }

  destroy(): void {
    this.destroyed = true;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.resizeObserver) {
      this.resizeObserver.disconnect();
      this.resizeObserver = null;
    }
    window.removeEventListener('resize', this.onWindowResizeBound);
    this.canvas.removeEventListener('pointerdown', this.onPointerDownBound);
    this.canvas.removeEventListener('pointermove', this.onPointerMoveBound);
    this.keyFlashUntil.clear();
  }

  private getCurrentSec(nowMs: number): number {
    if (!this.isPlaying) return this.anchorSec;
    const delta = Math.max(0, Math.min(MAX_EXTRAPOLATION_SEC, (nowMs - this.anchorNowMs) / 1000));
    return this.anchorSec + delta;
  }

  private hasActiveFlashes(nowMs: number): boolean {
    for (const [midi, until] of this.keyFlashUntil) {
      if (until <= nowMs) {
        this.keyFlashUntil.delete(midi);
      }
    }
    return this.keyFlashUntil.size > 0;
  }

  private ensureLoop(): void {
    if (this.destroyed || this.rafId !== null) return;
    this.rafId = requestAnimationFrame((now) => {
      this.rafId = null;
      if (this.destroyed) return;
      this.render(now);
      if (this.isPlaying || this.hasActiveFlashes(now)) {
        this.ensureLoop();
      }
    });
  }

  private requestRender(): void {
    if (this.destroyed) return;
    if (this.isPlaying || this.keyFlashUntil.size > 0) {
      this.ensureLoop();
      return;
    }
    if (this.rafId !== null) return;
    this.rafId = requestAnimationFrame((now) => {
      this.rafId = null;
      if (this.destroyed) return;
      this.render(now);
    });
  }

  private extractNotes(score: ScoreData): RollNote[] {
    const defaultInst = inferDefaultInstrument(score);
    const tabMapped: Array<{
      startSec: number;
      endSec: number;
      midi: number;
      velocity: number;
      stringNumber: number;
      fret: number;
      pitchBends?: PitchBendPoint[];
      used: boolean;
    }> = (score.tab_notes ?? []).map((tn: TabNote) => {
      const startSec = tickToSec(score, tn.tick);
      const endSec = Math.max(
        startSec + 0.05,
        tickToSec(score, tn.tick + Math.max(1, tn.duration_ticks)),
      );
      return {
        startSec,
        endSec,
        midi: Math.round(tn.midi_pitch),
        velocity: normalizeVelocity(tn.velocity),
        stringNumber: tn.string_number,
        fret: tn.fret,
        pitchBends: tn.pitch_bends,
        used: false,
      };
    });

    const tabByMidi = new Map<number, typeof tabMapped>();
    for (const tm of tabMapped) {
      const list = tabByMidi.get(tm.midi);
      if (list) list.push(tm);
      else tabByMidi.set(tm.midi, [tm]);
    }

    const notes: RollNote[] = [];
    const scoreNotes: ScoreNoteEvent[] = score.notes ?? [];

    if (scoreNotes.length > 0) {
      for (const ev of scoreNotes) {
        const midi = clamp(Math.round(ev.midi_pitch), MIN_CLAMP_MIDI, MAX_CLAMP_MIDI);
        const startSec = Math.max(0, Number(ev.start_sec) || 0);
        const rawEnd = Number(ev.end_sec);
        const endSec = Math.max(startSec + 0.05, Number.isFinite(rawEnd) ? rawEnd : startSec + 0.2);
        const inst = normalizeInstrument(ev.instrument);
        const instrument: RollInstrument =
          ev.instrument && ev.instrument.trim().length > 0 ? inst : defaultInst;

        let stringNumber: number | undefined;
        let fret: number | undefined;
        let pitchBends = ev.pitch_bends;

        const candidates = tabByMidi.get(midi);
        if (candidates) {
          let bestIdx = -1;
          let bestDelta = Infinity;
          for (let i = 0; i < candidates.length; i++) {
            const c = candidates[i];
            if (c.used) continue;
            const dt = Math.abs(c.startSec - startSec);
            if (dt <= 0.14 && dt < bestDelta) {
              bestDelta = dt;
              bestIdx = i;
            }
          }
          if (bestIdx >= 0) {
            const matched = candidates[bestIdx];
            matched.used = true;
            stringNumber = matched.stringNumber;
            fret = matched.fret;
            if ((!pitchBends || pitchBends.length === 0) && matched.pitchBends?.length) {
              pitchBends = matched.pitchBends;
            }
          }
        }

        notes.push({
          midi,
          startSec,
          endSec,
          velocity: normalizeVelocity(ev.velocity),
          instrument,
          isDrum: isDrumInstrument(ev.instrument),
          noteName: ev.note_name?.trim() || midiName(midi),
          stringNumber,
          fret,
          pitchBends,
        });
      }
    } else {
      for (const tm of tabMapped) {
        const midi = clamp(tm.midi, MIN_CLAMP_MIDI, MAX_CLAMP_MIDI);
        notes.push({
          midi,
          startSec: tm.startSec,
          endSec: tm.endSec,
          velocity: tm.velocity,
          instrument: defaultInst,
          isDrum: false,
          noteName: midiName(midi),
          stringNumber: tm.stringNumber,
          fret: tm.fret,
          pitchBends: tm.pitchBends,
        });
      }
    }

    notes.sort((a, b) => a.startSec - b.startSec || a.midi - b.midi);
    return notes;
  }

  private rebuildActiveNotes(): void {
    const mode = this.mode;
    this.hasPianoNotes = this.allNotes.some((n) => n.instrument === 'piano');
    let filtered: RollNote[];

    if (mode === 'all') {
      filtered = this.allNotes;
    } else if (this.arrangeMode) {
      const harmonic = this.allNotes.filter((n) => !n.isDrum);
      filtered = harmonic.length > 0 ? harmonic : this.allNotes;
    } else if (mode === 'piano') {
      filtered = this.allNotes.filter((n) => n.instrument === 'piano');
    } else if (mode === 'vocals') {
      filtered = this.allNotes.filter((n) => n.instrument === 'vocals');
    } else if (mode === 'guitar' || mode === 'dropd') {
      filtered = this.allNotes.filter(
        (n) => n.instrument === 'guitar' || n.instrument === 'dropd',
      );
    } else {
      filtered = this.allNotes.filter((n) => n.instrument === mode);
    }

    this.activeNotes = filtered;

    // Precompute prefix max endSec so visibility culling runs in O(log N).
    const maxEnds = new Float64Array(filtered.length);
    let running = -1;
    for (let i = 0; i < filtered.length; i++) {
      if (filtered[i].endSec > running) running = filtered[i].endSec;
      maxEnds[i] = running;
    }
    this.prefixMaxEnd = maxEnds;

    if (this.isFretboardMode() && this.score && !this.arrangeMode) {
      const preset = TUNING_PRESETS[mode as 'guitar' | 'dropd' | 'bass' | 'ukulele'];
      this.scoreMatchesModeTuning = tuningsMatch(this.score.open_midi ?? [], preset.openMidi);
    } else {
      this.scoreMatchesModeTuning = false;
    }

    this.rebuildFretAssignments();
    this.recomputePitchRange();
    this.rebuildKeyLayout();
  }

  private rebuildFretAssignments(): void {
    if (!this.isFretboardMode()) {
      this.fretAssignments = [];
      return;
    }
    const mode = this.mode as 'guitar' | 'dropd' | 'bass' | 'ukulele';
    const preset = TUNING_PRESETS[mode];
    this.fretAssignments = assignFretPositions(
      this.activeNotes,
      preset.openMidi,
      this.capo,
      this.scoreMatchesModeTuning,
      22,
    );
  }

  private shouldShowPianoKeyboard(): boolean {
    return this.mode === 'piano' || (this.mode === 'all' && this.hasPianoNotes);
  }

  private recomputePitchRange(): void {
    if (this.activeNotes.length === 0) {
      this.minMidi = this.mode === 'vocals' ? 48 : DEFAULT_MIN_MIDI;
      this.maxMidi = this.mode === 'vocals' ? 79 : DEFAULT_MAX_MIDI;
      return;
    }

    let lo = 127;
    let hi = 0;
    for (let i = 0; i < this.activeNotes.length; i++) {
      const m = this.activeNotes[i].midi;
      if (m < lo) lo = m;
      if (m > hi) hi = m;
    }

    if (this.mode === 'vocals') {
      const paddedLo = clamp(lo - 3, MIN_CLAMP_MIDI, MAX_CLAMP_MIDI - 12);
      const paddedHi = clamp(hi + 3, paddedLo + 12, MAX_CLAMP_MIDI);
      this.minMidi = paddedLo;
      this.maxMidi = paddedHi;
      return;
    }

    // Pad by ~3 semitones and snap to comfortable C..B bounds, hard-capped at 50 semitones.
    let snappedLo = Math.floor((lo - 3) / 12) * 12;
    let snappedHi = Math.ceil((hi + 3) / 12) * 12 - 1;
    if (snappedHi - snappedLo < 24) {
      const mid = Math.round((lo + hi) * 0.5);
      snappedLo = Math.floor((mid - 14) / 12) * 12;
      snappedHi = snappedLo + 35;
    }
    const MAX_SPAN = 50;
    if (snappedHi - snappedLo > MAX_SPAN) {
      // Center the 50-semitone window on note density (median pitch).
      const sorted = this.activeNotes.map((n) => n.midi).sort((a, b) => a - b);
      const median = sorted[sorted.length >> 1] ?? Math.round((lo + hi) * 0.5);
      const half = Math.floor(MAX_SPAN / 2);
      snappedLo = clamp(Math.floor((median - half) / 12) * 12, MIN_CLAMP_MIDI, MAX_CLAMP_MIDI - MAX_SPAN);
      snappedHi = clamp(snappedLo + MAX_SPAN, snappedLo + 24, MAX_CLAMP_MIDI);
    }

    this.minMidi = clamp(snappedLo, MIN_CLAMP_MIDI, MAX_CLAMP_MIDI - 12);
    this.maxMidi = clamp(snappedHi, this.minMidi + 11, MAX_CLAMP_MIDI);
  }

  private isFretboardMode(): boolean {
    return (
      this.mode === 'guitar' ||
      this.mode === 'dropd' ||
      this.mode === 'bass' ||
      this.mode === 'ukulele'
    );
  }

  private getKeyboardHeight(): number {
    return clamp(Math.round(this.height * 0.26), 64, 96);
  }

  private getStrikeY(): number {
    if (this.isFretboardMode()) return Math.max(80, this.height - 54);
    if (this.mode === 'vocals') return Math.max(80, this.height - 56);
    return Math.max(80, this.height - this.getKeyboardHeight());
  }

  private rebuildKeyLayout(): void {
    const rects: KeyRect[] = [];
    const kbH = this.getKeyboardHeight();
    const kbY = this.height - kbH;
    const whiteMidis: number[] = [];

    for (let m = this.minMidi; m <= this.maxMidi; m++) {
      if (!isBlackKey(m)) whiteMidis.push(m);
    }
    const whiteCount = Math.max(1, whiteMidis.length);
    const whiteW = this.width / whiteCount;
    const blackW = whiteW * 0.62;
    const blackH = kbH * 0.62;

    const whiteIndex = new Map<number, number>();
    for (let i = 0; i < whiteMidis.length; i++) {
      const m = whiteMidis[i];
      whiteIndex.set(m, i);
      rects.push({
        midi: m,
        isBlack: false,
        x: i * whiteW,
        y: kbY,
        w: whiteW,
        h: kbH,
      });
    }

    for (let m = this.minMidi; m <= this.maxMidi; m++) {
      if (!isBlackKey(m)) continue;
      const prevWhite = whiteIndex.get(m - 1);
      if (prevWhite === undefined) continue;
      const boundaryX = (prevWhite + 1) * whiteW;
      rects.push({
        midi: m,
        isBlack: true,
        x: boundaryX - blackW * 0.5,
        y: kbY,
        w: blackW,
        h: blackH,
      });
    }

    this.keyRects = rects;
  }

  private hitTestPianoKey(x: number, y: number): number | null {
    // Check black keys first since they overlap white keys vertically.
    for (let i = this.keyRects.length - 1; i >= 0; i--) {
      const r = this.keyRects[i];
      if (!r.isBlack) continue;
      if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) {
        return r.midi;
      }
    }
    for (let i = 0; i < this.keyRects.length; i++) {
      const r = this.keyRects[i];
      if (r.isBlack) continue;
      if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) {
        return r.midi;
      }
    }
    return null;
  }

  private handlePointerDown(ev: PointerEvent): void {
    const rect = this.canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    const strikeY = this.getStrikeY();

    if (this.shouldShowPianoKeyboard() && y >= strikeY) {
      const midi = this.hitTestPianoKey(x, y);
      if (midi !== null) {
        if (!prefersReducedMotion()) {
          this.keyFlashUntil.set(midi, performance.now() + KEY_FLASH_MS);
        }
        this.opts.onKeyClick?.(midi);
        this.ensureLoop();
      }
      return;
    }

    if (y < strikeY && this.score && this.activeNotes.length > 0 && this.opts.onSeek) {
      const curSec = this.getCurrentSec(performance.now());
      const frac = clamp((strikeY - y) / Math.max(1, strikeY), 0, 1);
      const target = clamp(
        curSec + frac * this.lookAheadSec,
        0,
        Math.max(0, this.score.duration_sec || curSec + this.lookAheadSec),
      );
      this.opts.onSeek(target);
    }
  }

  private handlePointerMove(ev: PointerEvent): void {
    const rect = this.canvas.getBoundingClientRect();
    const y = ev.clientY - rect.top;
    const strikeY = this.getStrikeY();
    if (this.shouldShowPianoKeyboard() && y >= strikeY) {
      this.canvas.style.cursor = 'pointer';
    } else if (this.opts.onSeek && this.score && this.activeNotes.length > 0 && y < strikeY) {
      this.canvas.style.cursor = 'ns-resize';
    } else {
      this.canvas.style.cursor = 'default';
    }
  }

  private findVisibleStartIndex(winStart: number): number {
    const maxEnds = this.prefixMaxEnd;
    let lo = 0;
    let hi = maxEnds.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (maxEnds[mid] < winStart) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  private render(nowMs: number): void {
    const ctx = this.ctx;
    if (!ctx) return;

    this.theme = readRollTheme(this.canvas);
    const w = this.width;
    const h = this.height;
    const curSec = this.getCurrentSec(nowMs);
    const strikeY = this.getStrikeY();
    const lookAhead = this.lookAheadSec;
    const winStart = curSec - PAST_WINDOW_SEC;
    const winEnd = curSec + lookAhead;

    // Warm dark scope backdrop from CSS theme tokens.
    const bgGrad = ctx.createLinearGradient(0, 0, 0, strikeY);
    bgGrad.addColorStop(0, shadeHex(this.theme.bg, 0.85));
    bgGrad.addColorStop(0.65, this.theme.bg);
    bgGrad.addColorStop(1, liftHex(this.theme.bg, 0.04));
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    if (this.isFretboardMode()) {
      this.renderFretboard(ctx, w, h, strikeY, curSec, winStart, winEnd, lookAhead);
    } else if (this.mode === 'vocals') {
      this.renderVocals(ctx, w, h, strikeY, curSec, winStart, winEnd, lookAhead);
    } else {
      this.renderPianoRoll(ctx, w, h, strikeY, curSec, winStart, winEnd, lookAhead, nowMs);
    }

    if (this.activeNotes.length === 0) {
      this.renderEmptyOverlay(ctx, w, strikeY);
    }
  }

  private drawBeatGrid(
    ctx: CanvasRenderingContext2D,
    w: number,
    strikeY: number,
    curSec: number,
    winStart: number,
    winEnd: number,
    lookAhead: number,
  ): void {
    const score = this.score;
    if (!score) return;

    const beats = score.beats_sec;
    const beatsPerMeasure = Math.max(1, score.beats_per_measure || 4);
    const pxPerSec = strikeY / lookAhead;

    ctx.save();
    ctx.font = `500 10px ${this.theme.fontMono}`;
    ctx.textBaseline = 'bottom';

    const drawLine = (beatSec: number, isDownbeat: boolean, measureNum: number) => {
      const y = strikeY - (beatSec - curSec) * pxPerSec;
      if (y < -2 || y > strikeY + 2) return;
      const py = Math.round(y) + 0.5;
      ctx.strokeStyle = isDownbeat
        ? 'rgba(244, 238, 225, 0.14)'
        : 'rgba(244, 238, 225, 0.055)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(w, py);
      ctx.stroke();

      if (isDownbeat && y > 14 && y < strikeY - 6) {
        ctx.fillStyle = 'rgba(244, 238, 225, 0.28)';
        ctx.fillText(`M${measureNum}`, 8, py - 3);
      }
    };

    if (beats && beats.length >= 2) {
      let lo = 0;
      let hi = beats.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (beats[mid] < winStart) lo = mid + 1;
        else hi = mid;
      }
      for (let i = lo; i < beats.length; i++) {
        const t = beats[i];
        if (t > winEnd) break;
        const isDownbeat = i % beatsPerMeasure === 0;
        drawLine(t, isDownbeat, Math.floor(i / beatsPerMeasure) + 1);
      }
    } else {
      const bpm = score.tempo_bpm > 0 ? score.tempo_bpm : 120;
      const beatDur = 60 / bpm;
      const firstIdx = Math.max(0, Math.floor(winStart / beatDur));
      const lastIdx = Math.ceil(winEnd / beatDur);
      for (let i = firstIdx; i <= lastIdx; i++) {
        const isDownbeat = i % beatsPerMeasure === 0;
        drawLine(i * beatDur, isDownbeat, Math.floor(i / beatsPerMeasure) + 1);
      }
    }

    ctx.restore();
  }

  private renderPianoRoll(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    strikeY: number,
    curSec: number,
    winStart: number,
    winEnd: number,
    lookAhead: number,
    nowMs: number,
  ): void {
    const showPianoKeys = this.shouldShowPianoKeyboard();
    const reducedMotion = prefersReducedMotion();
    const keyByMidi = new Map<number, KeyRect>();
    for (let i = 0; i < this.keyRects.length; i++) {
      keyByMidi.set(this.keyRects[i].midi, this.keyRects[i]);
    }
    // Map every semitone to a uniform chromatic lane when rendering non-piano multi-instrument mode.
    const midiCount = Math.max(12, this.maxMidi - this.minMidi + 1);
    const chromLaneW = w / midiCount;

    // Subtle column shading for black-key lanes and octave C lines.
    ctx.save();
    if (showPianoKeys) {
      for (let i = 0; i < this.keyRects.length; i++) {
        const kr = this.keyRects[i];
        if (!kr.isBlack) continue;
        ctx.fillStyle = 'rgba(0, 0, 0, 0.22)';
        ctx.fillRect(kr.x, 0, kr.w, strikeY);
      }
    } else {
      for (let m = this.minMidi; m <= this.maxMidi; m++) {
        if (!isBlackKey(m)) continue;
        const lx = (m - this.minMidi) * chromLaneW;
        ctx.fillStyle = 'rgba(0, 0, 0, 0.16)';
        ctx.fillRect(lx, 0, chromLaneW, strikeY);
      }
    }

    ctx.font = `500 10px ${this.theme.fontMono}`;
    ctx.textBaseline = 'top';
    for (let m = this.minMidi; m <= this.maxMidi; m++) {
      if (((m % 12) + 12) % 12 !== 0) continue;
      const lx = showPianoKeys
        ? Math.round(keyByMidi.get(m)?.x ?? 0) + 0.5
        : Math.round((m - this.minMidi) * chromLaneW) + 0.5;
      ctx.strokeStyle = rgba(this.theme.paper, 0.09);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(lx, 0);
      ctx.lineTo(lx, strikeY);
      ctx.stroke();

      ctx.fillStyle = rgba(this.theme.paper, 0.32);
      ctx.fillText(midiName(m), lx + 4, 6);
    }
    ctx.restore();

    this.drawBeatGrid(ctx, w, strikeY, curSec, winStart, winEnd, lookAhead);

    // Clip falling tiles to the lane area above the keyboard / lane strip.
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, w, strikeY);
    ctx.clip();

    const pxPerSec = strikeY / lookAhead;
    const activeKeys = new Map<number, ActiveKeyInfo>();
    const startIdx = this.findVisibleStartIndex(winStart);
    const notes = this.activeNotes;

    // Pass 1: white-key tiles behind; Pass 2: black-key tiles slightly in front.
    for (let pass = 0; pass < 2; pass++) {
      const drawBlack = pass === 1;
      for (let i = startIdx; i < notes.length; i++) {
        const n = notes[i];
        if (n.startSec > winEnd) break;
        if (n.endSec < winStart) continue;
        if (isBlackKey(n.midi) !== drawBlack) continue;

        let tileX: number;
        let tileW: number;
        if (showPianoKeys) {
          const kr = keyByMidi.get(n.midi);
          if (!kr) continue;
          if (drawBlack) {
            tileX = kr.x + 1;
            tileW = Math.max(4, kr.w - 2);
          } else {
            // Inset white-key tiles cleanly away from adjacent black-key columns so edges don't get occluded.
            const prevBlack = isBlackKey(n.midi - 1) ? keyByMidi.get(n.midi - 1) : undefined;
            const nextBlack = isBlackKey(n.midi + 1) ? keyByMidi.get(n.midi + 1) : undefined;
            const leftEdge = prevBlack ? prevBlack.x + prevBlack.w + 1 : kr.x + 1.5;
            const rightEdge = nextBlack ? nextBlack.x - 1 : kr.x + kr.w - 1.5;
            const unobstructedW = rightEdge - leftEdge;
            if (unobstructedW >= 6) {
              tileX = leftEdge;
              tileW = unobstructedW;
            } else {
              tileX = kr.x + 1.5;
              tileW = Math.max(4, kr.w - 3);
            }
          }
        } else {
          tileX = (n.midi - this.minMidi) * chromLaneW + 1;
          tileW = Math.max(4, chromLaneW - 2);
        }

        const yBottom = strikeY - (n.startSec - curSec) * pxPerSec;
        const yTop = strikeY - (n.endSec - curSec) * pxPerSec;
        const rawH = yBottom - yTop;
        const tileH = Math.max(10, rawH - 1.5);
        const drawY = rawH < 12 ? yBottom - tileH : yTop + 0.75;

        const baseColor = this.theme.colors[n.instrument];
        const isActive = n.startSec <= curSec && n.endSec >= curSec;

        if (isActive) {
          const prev = activeKeys.get(n.midi);
          if (!prev || n.velocity >= prev.velocity) {
            activeKeys.set(n.midi, {
              color: baseColor,
              velocity: n.velocity,
              instrument: n.instrument,
            });
          }
        }

        const velBrightness = 0.72 + n.velocity * 0.34;
        const topColor = isActive
          ? liftHex(baseColor, 0.32)
          : shadeHex(baseColor, velBrightness * 1.12);
        const botColor = isActive
          ? baseColor
          : shadeHex(baseColor, velBrightness * 0.8);

        if (isActive && !reducedMotion) {
          ctx.save();
          ctx.shadowColor = baseColor;
          ctx.shadowBlur = 14;
          ctx.fillStyle = baseColor;
          roundRectPath(ctx, tileX, drawY, tileW, tileH, 4.5);
          ctx.fill();
          ctx.restore();
        }

        const tileGrad = ctx.createLinearGradient(0, drawY, 0, drawY + tileH);
        tileGrad.addColorStop(0, topColor);
        tileGrad.addColorStop(1, botColor);
        ctx.fillStyle = tileGrad;
        roundRectPath(ctx, tileX, drawY, tileW, tileH, 4.5);
        ctx.fill();

        // Crisp subtle top sheen and dark separator outline.
        ctx.strokeStyle = isActive
          ? rgba(this.theme.paper, 0.85)
          : 'rgba(10, 10, 12, 0.65)';
        ctx.lineWidth = isActive ? 1.4 : 1;
        ctx.stroke();

        // Subtle curved bend spine inside tile when pitch bends are present.
        if (hasSignificantBend(n.pitchBends) && n.pitchBends && tileH >= 16) {
          const steps = Math.max(4, Math.min(18, Math.round(tileH / 6)));
          ctx.save();
          ctx.beginPath();
          for (let s = 0; s <= steps; s++) {
            const p = s / steps;
            const cents = bendAtProgress(n.pitchBends, p, n.startSec, n.endSec);
            const offset = clamp((cents / 200) * (tileW * 0.45), -tileW * 0.44, tileW * 0.44);
            const px = tileX + tileW * 0.5 + offset;
            const py = drawY + tileH - p * tileH;
            if (s === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.strokeStyle = isActive ? this.theme.paper : rgba(this.theme.paper, 0.72);
          ctx.lineWidth = 1.6;
          ctx.lineCap = 'round';
          ctx.stroke();
          ctx.restore();
        }

        // Note label only when text fits cleanly inside the tile width.
        if (tileH >= 20 && tileW >= 14) {
          ctx.save();
          ctx.font = `600 10px ${this.theme.fontMono}`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'bottom';
          ctx.fillStyle = isLightColor(baseColor)
            ? 'rgba(20, 18, 14, 0.86)'
            : rgba(this.theme.paper, 0.94);
          drawFittedText(ctx, n.noteName, tileX + tileW * 0.5, drawY + tileH - 3, tileW - 4);
          ctx.restore();
        }
      }
    }

    // Soft upward strike-line bloom for currently sounding keys.
    if (!reducedMotion) {
      for (const [midi, info] of activeKeys) {
        const cx = showPianoKeys
          ? (() => {
              const kr = keyByMidi.get(midi);
              return kr ? kr.x + kr.w * 0.5 : -100;
            })()
          : (midi - this.minMidi + 0.5) * chromLaneW;
        const laneSpan = showPianoKeys ? (keyByMidi.get(midi)?.w ?? 14) : chromLaneW;
        if (cx < -50) continue;
        const rad = Math.max(16, laneSpan * 1.15);
        const bloom = ctx.createRadialGradient(cx, strikeY, 1, cx, strikeY, rad);
        bloom.addColorStop(0, rgba(info.color, 0.65));
        bloom.addColorStop(0.5, rgba(info.color, 0.22));
        bloom.addColorStop(1, rgba(info.color, 0));
        ctx.fillStyle = bloom;
        ctx.fillRect(cx - rad, strikeY - rad, rad * 2, rad);
      }
    }

    if (this.liveMidi !== null) {
      const lx = showPianoKeys ? keyByMidi.get(this.liveMidi)?.x : (this.liveMidi - this.minMidi) * chromLaneW;
      const lw = showPianoKeys ? keyByMidi.get(this.liveMidi)?.w : chromLaneW;
      if (lx !== undefined && lw !== undefined) {
        const cx = lx + lw * 0.5;
        const grad = ctx.createLinearGradient(0, 0, 0, strikeY);
        grad.addColorStop(0, rgba(this.theme.colors.vocals, 0));
        grad.addColorStop(0.75, rgba(this.theme.colors.vocals, 0.08));
        grad.addColorStop(1, rgba(this.theme.colors.vocals, 0.28));
        ctx.fillStyle = grad;
        ctx.fillRect(lx, 0, lw, strikeY);

        if (!reducedMotion) {
          const glow = ctx.createRadialGradient(cx, strikeY, 2, cx, strikeY, Math.max(18, lw * 1.2));
          glow.addColorStop(0, rgba(this.theme.paper, 0.6));
          glow.addColorStop(0.5, rgba(this.theme.colors.vocals, 0.25));
          glow.addColorStop(1, rgba(this.theme.colors.vocals, 0));
          ctx.fillStyle = glow;
          ctx.fillRect(cx - lw * 1.2, strikeY - lw * 1.2, lw * 2.4, lw * 1.2);
        }
      }
    }

    ctx.restore();

    // Crisp strike line accent bar above the keyboard or chromatic lane strip.
    const strikeGrad = ctx.createLinearGradient(0, strikeY - 2, 0, strikeY + 2);
    strikeGrad.addColorStop(0, rgba(this.theme.colors.vocals, 0.16));
    strikeGrad.addColorStop(0.5, rgba(this.theme.paper, 0.55));
    strikeGrad.addColorStop(1, shadeHex(this.theme.bg, 0.7));
    ctx.fillStyle = strikeGrad;
    ctx.fillRect(0, strikeY - 2, w, 4);

    if (showPianoKeys) {
      this.renderPianoKeyboard(ctx, h, activeKeys, nowMs);
    } else {
      this.renderChromaticLaneStrip(ctx, w, h, strikeY, chromLaneW, activeKeys);
    }
  }

  private renderChromaticLaneStrip(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    strikeY: number,
    laneW: number,
    activeKeys: Map<number, ActiveKeyInfo>,
  ): void {
    const stripH = h - strikeY;
    ctx.fillStyle = shadeHex(this.theme.bg, 0.78);
    ctx.fillRect(0, strikeY, w, stripH);

    ctx.font = `600 10px ${this.theme.fontMono}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    for (let m = this.minMidi; m <= this.maxMidi; m++) {
      const x = (m - this.minMidi) * laneW;
      const active = activeKeys.get(m);
      const isLive = this.liveMidi === m;
      const isC = ((m % 12) + 12) % 12 === 0;
      if (active) {
        ctx.fillStyle = active.color;
        ctx.fillRect(x + 1, strikeY + 4, Math.max(2, laneW - 2), stripH - 8);
      } else if (isLive) {
        ctx.fillStyle = rgba(this.theme.colors.vocals, 0.55);
        ctx.fillRect(x + 1, strikeY + 4, Math.max(2, laneW - 2), stripH - 8);
      } else {
        ctx.fillStyle = isBlackKey(m) ? 'rgba(0,0,0,0.28)' : rgba(this.theme.paper, 0.06);
        ctx.fillRect(x + 0.5, strikeY + 4, Math.max(1, laneW - 1), stripH - 8);
      }
      if (isC || active || isLive) {
        ctx.fillStyle = active
          ? isLightColor(active.color)
            ? '#14120e'
            : this.theme.paper
          : rgba(this.theme.paper, isC ? 0.78 : 0.45);
        drawFittedText(ctx, midiName(m), x + laneW * 0.5, strikeY + stripH * 0.5, laneW - 2);
      }
    }

    // Compact badge clarifying this track has no piano stem (multi-instrument roll).
    if (this.allNotes.length > 0 && !this.hasPianoNotes) {
      const badge = 'All instruments · no piano detected';
      ctx.save();
      ctx.font = `500 10px ${this.theme.fontMono}`;
      const tw = ctx.measureText(badge).width + 14;
      const bx = w - tw - 10;
      const by = 8;
      ctx.fillStyle = rgba(this.theme.bg, 0.8);
      ctx.strokeStyle = rgba(this.theme.paper, 0.16);
      ctx.lineWidth = 1;
      roundRectPath(ctx, bx, by, tw, 20, 10);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = rgba(this.theme.paper, 0.78);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(badge, bx + tw * 0.5, by + 10.5);
      ctx.restore();
    }
  }

  private renderPianoKeyboard(
    ctx: CanvasRenderingContext2D,
    h: number,
    activeKeys: Map<number, ActiveKeyInfo>,
    nowMs: number,
  ): void {
    const kbH = this.getKeyboardHeight();
    const kbY = h - kbH;

    // Slight dark bed backing behind keys.
    ctx.fillStyle = '#0d0d0f';
    ctx.fillRect(0, kbY, this.width, kbH);

    // White keys.
    for (let i = 0; i < this.keyRects.length; i++) {
      const kr = this.keyRects[i];
      if (kr.isBlack) continue;

      const active = activeKeys.get(kr.midi);
      const flashUntil = this.keyFlashUntil.get(kr.midi) ?? 0;
      const flash = flashUntil > nowMs ? (flashUntil - nowMs) / KEY_FLASH_MS : 0;
      const isLive = this.liveMidi === kr.midi;

      let fillGrad: CanvasGradient;
      if (active) {
        fillGrad = ctx.createLinearGradient(0, kr.y, 0, kr.y + kr.h);
        fillGrad.addColorStop(0, shadeHex(active.color, 0.85));
        fillGrad.addColorStop(0.28, active.color);
        fillGrad.addColorStop(1, liftHex(active.color, 0.3));
      } else if (flash > 0) {
        fillGrad = ctx.createLinearGradient(0, kr.y, 0, kr.y + kr.h);
        fillGrad.addColorStop(0, '#6ee8ca');
        fillGrad.addColorStop(1, '#f4eee1');
      } else if (isLive) {
        fillGrad = ctx.createLinearGradient(0, kr.y, 0, kr.y + kr.h);
        fillGrad.addColorStop(0, '#6ee8ca');
        fillGrad.addColorStop(0.65, '#f0d295');
        fillGrad.addColorStop(1, '#f4eee1');
      } else {
        fillGrad = ctx.createLinearGradient(0, kr.y, 0, kr.y + kr.h);
        fillGrad.addColorStop(0, '#e1d7c4');
        fillGrad.addColorStop(0.08, '#f0eadc');
        fillGrad.addColorStop(0.88, '#ebe3d1');
        fillGrad.addColorStop(1, '#d3c7b0');
      }

      ctx.fillStyle = fillGrad;
      ctx.fillRect(kr.x + 0.5, kr.y, Math.max(1, kr.w - 1), kr.h - 1);

      // Subtle right divider.
      ctx.fillStyle = '#a79b86';
      ctx.fillRect(kr.x + kr.w - 0.75, kr.y, 0.75, kr.h);

      // Bottom lip bevel.
      ctx.fillStyle = active ? shadeHex(active.color, 0.55) : '#c0b39b';
      ctx.fillRect(kr.x + 0.5, kr.y + kr.h - 3, Math.max(1, kr.w - 1), 3);

      // Label C keys only when text fits inside the white key width.
      if (((kr.midi % 12) + 12) % 12 === 0 && kr.w >= 12) {
        ctx.save();
        ctx.font = `600 10px ${this.theme.fontMono}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillStyle = active
          ? isLightColor(active.color)
            ? 'rgba(20, 18, 14, 0.85)'
            : rgba(this.theme.paper, 0.95)
          : '#6b6152';
        drawFittedText(ctx, midiName(kr.midi), kr.x + kr.w * 0.5, kr.y + kr.h - 6, kr.w - 3);
        ctx.restore();
      }
    }

    // Black keys with subtle drop shadows onto neighboring white keys.
    for (let i = 0; i < this.keyRects.length; i++) {
      const kr = this.keyRects[i];
      if (!kr.isBlack) continue;

      const active = activeKeys.get(kr.midi);
      const flashUntil = this.keyFlashUntil.get(kr.midi) ?? 0;
      const flash = flashUntil > nowMs ? (flashUntil - nowMs) / KEY_FLASH_MS : 0;
      const isLive = this.liveMidi === kr.midi;

      // Cast drop shadow.
      ctx.fillStyle = 'rgba(0, 0, 0, 0.42)';
      roundRectPath(ctx, kr.x - 1, kr.y, kr.w + 2, kr.h + 2.5, 3);
      ctx.fill();

      const grad = ctx.createLinearGradient(0, kr.y, 0, kr.y + kr.h);
      if (active) {
        grad.addColorStop(0, shadeHex(active.color, 0.55));
        grad.addColorStop(0.55, active.color);
        grad.addColorStop(1, liftHex(active.color, 0.25));
      } else if (flash > 0) {
        grad.addColorStop(0, '#a3711d');
        grad.addColorStop(1, '#6ee8ca');
      } else if (isLive) {
        grad.addColorStop(0, '#8d6219');
        grad.addColorStop(0.6, '#6ee8ca');
        grad.addColorStop(1, '#f4eee1');
      } else {
        grad.addColorStop(0, '#2a2a2f');
        grad.addColorStop(0.65, '#1b1b1e');
        grad.addColorStop(1, '#111419');
      }

      ctx.fillStyle = grad;
      roundRectPath(ctx, kr.x, kr.y, kr.w, kr.h, 3);
      ctx.fill();

      // Glossy top-edge rim highlight.
      ctx.strokeStyle = active
        ? rgba('#f4eee1', 0.65)
        : 'rgba(244, 238, 225, 0.14)';
      ctx.lineWidth = 1;
      ctx.stroke();

      if (!active && !isLive && flash <= 0 && kr.w >= 8) {
        ctx.fillStyle = 'rgba(244, 238, 225, 0.08)';
        ctx.fillRect(kr.x + 2, kr.y + 3, Math.max(2, kr.w - 4), Math.max(4, kr.h - 12));
      }
    }
  }

  private renderFretboard(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    strikeY: number,
    curSec: number,
    winStart: number,
    winEnd: number,
    lookAhead: number,
  ): void {
    const reducedMotion = prefersReducedMotion();
    const mode = this.mode as 'guitar' | 'dropd' | 'bass' | 'ukulele';
    const preset = TUNING_PRESETS[mode];
    const numStrings = preset.openMidi.length;
    const marginX = clamp(Math.round(w * 0.1), 24, 96);
    const boardW = Math.max(120, w - marginX * 2);
    const laneW = boardW / numStrings;
    const nutH = h - strikeY;

    // Slight warm fretboard wooden-graphite panel tint.
    const boardGrad = ctx.createLinearGradient(marginX, 0, marginX + boardW, 0);
    boardGrad.addColorStop(0, shadeHex(this.theme.bg, 0.88));
    boardGrad.addColorStop(0.5, liftHex(this.theme.bg, 0.04));
    boardGrad.addColorStop(1, shadeHex(this.theme.bg, 0.88));
    ctx.fillStyle = boardGrad;
    ctx.fillRect(marginX, 0, boardW, strikeY);

    // Side rails.
    ctx.fillStyle = rgba(this.theme.paper, 0.12);
    ctx.fillRect(marginX, 0, 1, strikeY);
    ctx.fillRect(marginX + boardW - 1, 0, 1, strikeY);

    this.drawBeatGrid(ctx, w, strikeY, curSec, winStart, winEnd, lookAhead);

    // Determine visible notes using pre-solved string assignments so chords never jump mid-scroll.
    const pxPerSec = strikeY / lookAhead;
    const startIdx = this.findVisibleStartIndex(winStart);
    const notes = this.activeNotes;
    const activeLanes = new Map<
      number,
      { color: string; fret: number; openFret: number; oob: boolean; startSec: number; velocity: number }
    >();

    interface VisibleFretTile {
      lane: number;
      stringNumber: number;
      fret: number;
      dispFret: number;
      oob: boolean;
      yTop: number;
      yBottom: number;
      isActive: boolean;
      color: string;
      velocity: number;
      bends?: PitchBendPoint[];
      startSec: number;
      endSec: number;
    }

    const tiles: VisibleFretTile[] = [];
    for (let i = startIdx; i < notes.length; i++) {
      const n = notes[i];
      if (n.startSec > winEnd) break;
      if (n.endSec < winStart) continue;

      const assigned = this.fretAssignments[i];
      if (!assigned) continue;
      const { stringNumber, fret } = assigned;
      const lane = numStrings - stringNumber; // Left = low string (ukulele: G4 re-entrant).
      const dispFret = fret - this.capo;
      const oob = dispFret < 0;
      const isActive = n.startSec <= curSec && n.endSec >= curSec;
      const color = oob
        ? '#b86b66'
        : mode === 'guitar' || mode === 'dropd'
          ? this.theme.colors[n.instrument]
          : this.theme.colors[mode];

      if (isActive) {
        const prev = activeLanes.get(lane);
        if (
          !prev ||
          n.startSec > prev.startSec + 0.005 ||
          (Math.abs(n.startSec - prev.startSec) <= 0.005 && n.velocity >= prev.velocity)
        ) {
          activeLanes.set(lane, {
            color,
            fret: dispFret,
            openFret: fret,
            oob,
            startSec: n.startSec,
            velocity: n.velocity,
          });
        }
      }

      const yBottom = strikeY - (n.startSec - curSec) * pxPerSec;
      const yTop = strikeY - (n.endSec - curSec) * pxPerSec;
      tiles.push({
        lane,
        stringNumber,
        fret,
        dispFret,
        oob,
        yTop,
        yBottom,
        isActive,
        color,
        velocity: n.velocity,
        bends: n.pitchBends,
        startSec: n.startSec,
        endSec: n.endSec,
      });
    }

    // Solve optional live-pitch target marker in fretboard mode.
    const liveTarget =
      this.liveMidi !== null ? solveFretPosition(this.liveMidi, preset.openMidi, this.capo, 22) : null;
    const liveLane = liveTarget ? numStrings - liveTarget.stringNumber : -1;

    // String wires (re-entrant gauge order for ukulele: G4 thin, C4 thickest, E4 medium, A4 thin).
    const ukeGauges = [1.3, 3.0, 2.1, 1.2];
    for (let lane = 0; lane < numStrings; lane++) {
      const cx = marginX + (lane + 0.5) * laneW;
      const active = activeLanes.get(lane);
      const isLiveLane = lane === liveLane;
      const gauge =
        mode === 'ukulele'
          ? (ukeGauges[lane] ?? 1.5)
          : 1.2 + ((numStrings - 1 - lane) / Math.max(1, numStrings - 1)) * 2.2;

      if (active) {
        ctx.save();
        if (!reducedMotion) {
          ctx.shadowColor = active.color;
          ctx.shadowBlur = 10;
        }
        ctx.strokeStyle = liftHex(active.color, 0.3);
        ctx.lineWidth = gauge + 0.8;
        ctx.beginPath();
        ctx.moveTo(cx, 0);
        ctx.lineTo(cx, strikeY);
        ctx.stroke();
        ctx.restore();
      } else if (isLiveLane) {
        ctx.strokeStyle = rgba(this.theme.colors.vocals, 0.65);
        ctx.lineWidth = gauge + 0.6;
        ctx.beginPath();
        ctx.moveTo(cx, 0);
        ctx.lineTo(cx, strikeY);
        ctx.stroke();
      } else {
        ctx.strokeStyle =
          mode === 'ukulele'
            ? lane === 1
              ? 'rgba(201, 154, 108, 0.28)'
              : rgba(this.theme.paper, 0.18)
            : lane < Math.ceil(numStrings * 0.5)
              ? 'rgba(201, 154, 108, 0.24)'
              : rgba(this.theme.paper, 0.16);
        ctx.lineWidth = gauge;
        ctx.beginPath();
        ctx.moveTo(cx, 0);
        ctx.lineTo(cx, strikeY);
        ctx.stroke();
      }
    }

    // Draw falling fret tiles clipped to lane region.
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, w, strikeY);
    ctx.clip();

    // Group visible tiles by lane so consecutive tiles on the same string
    // leave at least a 3px gap and never smear over each other.
    const TILE_GAP_PX = 3;
    const tilesByLane = new Map<number, VisibleFretTile[]>();
    for (let i = 0; i < tiles.length; i++) {
      const list = tilesByLane.get(tiles[i].lane);
      if (list) list.push(tiles[i]);
      else tilesByLane.set(tiles[i].lane, [tiles[i]]);
    }
    const drawBounds = new Map<VisibleFretTile, { drawY: number; tileH: number }>();
    for (const laneTiles of tilesByLane.values()) {
      laneTiles.sort((a, b) => b.yBottom - a.yBottom);
      for (let k = 0; k < laneTiles.length; k++) {
        const t = laneTiles[k];
        const next = k + 1 < laneTiles.length ? laneTiles[k + 1] : null;
        const bot = t.yBottom - 1;
        const naturalTop = t.yTop + 1;
        const minAllowedTop = next ? next.yBottom - 1 + TILE_GAP_PX : -Infinity;
        const availH = bot - minAllowedTop;
        const isCrowded = (next !== null && availH < 25) || t.yBottom - t.yTop < 24;
        const minH = isCrowded ? 16 : 22;
        let drawTop = Math.min(naturalTop, bot - minH);
        if (next && drawTop < minAllowedTop) {
          drawTop = Math.min(bot - 6, minAllowedTop);
        }
        const tileH = Math.max(6, bot - drawTop);
        drawBounds.set(t, { drawY: bot - tileH, tileH });
      }
    }

    const tileMaxW = Math.min(laneW - 10, 62);
    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      const cx = marginX + (t.lane + 0.5) * laneW;
      const tileW = Math.max(24, tileMaxW);
      const bounds = drawBounds.get(t);
      const rawH = t.yBottom - t.yTop;
      const tileH = bounds ? bounds.tileH : Math.max(16, rawH - 2);
      const drawY = bounds ? bounds.drawY : rawH < 18 ? t.yBottom - tileH : t.yTop + 1;
      const drawX = cx - tileW * 0.5;

      const velBright = 0.76 + t.velocity * 0.3;
      if (t.isActive && !reducedMotion) {
        ctx.save();
        ctx.shadowColor = t.color;
        ctx.shadowBlur = 16;
        ctx.fillStyle = t.color;
        roundRectPath(ctx, drawX, drawY, tileW, tileH, 7);
        ctx.fill();
        ctx.restore();
      }

      const grad = ctx.createLinearGradient(0, drawY, 0, drawY + tileH);
      grad.addColorStop(0, t.isActive ? liftHex(t.color, 0.28) : shadeHex(t.color, velBright * 1.1));
      grad.addColorStop(1, t.isActive ? shadeHex(t.color, 0.92) : shadeHex(t.color, velBright * 0.78));
      ctx.fillStyle = grad;
      roundRectPath(ctx, drawX, drawY, tileW, tileH, 7);
      ctx.fill();

      ctx.save();
      if (t.oob) ctx.setLineDash([3, 2]);
      ctx.strokeStyle = t.isActive ? rgba(this.theme.paper, 0.9) : 'rgba(10, 10, 12, 0.72)';
      ctx.lineWidth = t.isActive ? 1.6 : 1;
      ctx.stroke();
      ctx.restore();

      // Subtle bend line inside sustained tiles mapped over [startSec, endSec].
      if (hasSignificantBend(t.bends) && t.bends && tileH >= 34) {
        const steps = Math.max(4, Math.min(16, Math.round(tileH / 7)));
        ctx.save();
        ctx.beginPath();
        for (let s = 0; s <= steps; s++) {
          const p = s / steps;
          const cents = bendAtProgress(t.bends, p, t.startSec, t.endSec);
          const ox = clamp((cents / 200) * (tileW * 0.36), -tileW * 0.36, tileW * 0.36);
          const px = cx + ox;
          const py = drawY + tileH - 22 - p * Math.max(8, tileH - 28);
          if (s === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = rgba(this.theme.paper, 0.85);
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
      }

      // Crisp bold fret badge centered inside compact tiles or anchored near
      // the leading (bottom) edge of sustained tiles.
      if (tileH >= 11) {
        const isCompact = tileH <= 24;
        const badgeY = isCompact ? drawY + tileH * 0.5 + 0.5 : drawY + tileH - 11;
        const fontSize = tileH < 18 ? 10 : isCompact ? 11 : 12;
        ctx.save();
        ctx.font = `700 ${fontSize}px ${this.theme.fontMono}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = isLightColor(t.color) && !t.oob ? '#14120e' : this.theme.paper;
        drawFittedText(ctx, t.oob ? `(${t.fret})` : String(t.dispFret), cx, badgeY, tileW - 4);
        ctx.restore();
      }
    }

    // Upward strike sparks on active lanes.
    if (!reducedMotion) {
      for (const [lane, info] of activeLanes) {
        const cx = marginX + (lane + 0.5) * laneW;
        const rad = Math.max(22, laneW * 0.65);
        const bloom = ctx.createRadialGradient(cx, strikeY, 2, cx, strikeY, rad);
        bloom.addColorStop(0, rgba(info.color, 0.72));
        bloom.addColorStop(0.45, rgba(info.color, 0.24));
        bloom.addColorStop(1, rgba(info.color, 0));
        ctx.fillStyle = bloom;
        ctx.fillRect(cx - rad, strikeY - rad, rad * 2, rad);
      }
    }

    ctx.restore();

    // Bottom bone/graphite nut bar with tuning labels and active indicators.
    const nutGrad = ctx.createLinearGradient(0, strikeY, 0, h);
    nutGrad.addColorStop(0, liftHex(this.theme.bg, 0.08));
    nutGrad.addColorStop(0.14, this.theme.bg);
    nutGrad.addColorStop(1, shadeHex(this.theme.bg, 0.75));
    ctx.fillStyle = nutGrad;
    ctx.fillRect(0, strikeY, w, nutH);

    // Top nut line (parchment bone accent).
    ctx.fillStyle = rgba(this.theme.paper, 0.42);
    ctx.fillRect(marginX, strikeY - 1.5, boardW, 3);

    for (let lane = 0; lane < numStrings; lane++) {
      const cx = marginX + (lane + 0.5) * laneW;
      const cy = strikeY + nutH * 0.52;
      const active = activeLanes.get(lane);
      const isLiveLane = liveTarget !== null && lane === liveLane;
      const pegR = clamp(Math.round(Math.min(laneW * 0.24, 17)), 12, 17);

      if (active) {
        const isOpen = active.fret === 0;
        if (isOpen) {
          // Open strings render as a distinct hollow ring at the nut.
          ctx.save();
          if (!reducedMotion) {
            ctx.shadowColor = active.color;
            ctx.shadowBlur = 12;
          }
          ctx.fillStyle = this.theme.bg;
          ctx.strokeStyle = active.color;
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.arc(cx, cy, pegR, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.restore();

          ctx.font = `700 11px ${this.theme.fontMono}`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillStyle = this.theme.paper;
          ctx.fillText('0', cx, cy + 0.5);
        } else {
          ctx.save();
          if (!reducedMotion) {
            ctx.shadowColor = active.color;
            ctx.shadowBlur = 14;
          }
          ctx.fillStyle = active.color;
          ctx.beginPath();
          ctx.arc(cx, cy, pegR, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();

          ctx.save();
          if (active.oob) ctx.setLineDash([3, 2]);
          ctx.strokeStyle = this.theme.paper;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(cx, cy, pegR, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();

          ctx.font = `700 11px ${this.theme.fontMono}`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillStyle = isLightColor(active.color) && !active.oob ? '#14120e' : this.theme.paper;
          ctx.fillText(active.oob ? `(${active.openFret})` : String(active.fret), cx, cy + 0.5);
        }
      } else if (isLiveLane && liveTarget) {
        const liveDisp = liveTarget.fret - this.capo;
        const isLiveOpen = liveDisp === 0;
        ctx.fillStyle = isLiveOpen ? this.theme.bg : this.theme.colors.vocals;
        ctx.strokeStyle = isLiveOpen ? this.theme.colors.vocals : this.theme.paper;
        ctx.lineWidth = isLiveOpen ? 2.5 : 1.6;
        ctx.beginPath();
        ctx.arc(cx, cy, pegR, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.font = `700 11px ${this.theme.fontMono}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = isLiveOpen ? this.theme.paper : '#14120e';
        ctx.fillText(liveDisp < 0 ? `(${liveTarget.fret})` : String(liveDisp), cx, cy + 0.5);
      } else {
        ctx.fillStyle = liftHex(this.theme.bg, 0.06);
        ctx.strokeStyle = rgba(this.theme.paper, 0.22);
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(cx, cy, pegR, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.font = `600 12px ${this.theme.fontMono}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = rgba(this.theme.paper, 0.82);
        ctx.fillText(preset.labels[lane], cx, cy + 0.5);
      }
    }

    if (this.capo > 0) {
      const label = `CAPO ${this.capo}`;
      ctx.save();
      ctx.font = `600 10px ${this.theme.fontMono}`;
      const tw = ctx.measureText(label).width + 14;
      const bx = w - tw - 12;
      const by = 10;
      ctx.fillStyle = rgba(this.theme.colors.vocals, 0.16);
      ctx.strokeStyle = rgba(this.theme.colors.vocals, 0.55);
      ctx.lineWidth = 1;
      roundRectPath(ctx, bx, by, tw, 20, 10);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = this.theme.colors.vocals;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, bx + tw * 0.5, by + 10.5);
      ctx.restore();
    }
  }

  private renderVocals(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    strikeY: number,
    curSec: number,
    winStart: number,
    winEnd: number,
    lookAhead: number,
  ): void {
    const padX = clamp(Math.round(w * 0.05), 16, 48);
    const spanW = Math.max(120, w - padX * 2);
    const midiSpan = Math.max(12, this.maxMidi - this.minMidi);
    const midiToX = (m: number) => padX + ((m - this.minMidi) / midiSpan) * spanW;
    const laneW = Math.max(14, Math.min(44, spanW / (midiSpan + 1)));
    const pxPerSec = strikeY / lookAhead;

    // Subtle vocal phrase backing spans.
    const phrases = this.score?.vocal_phrases;
    if (phrases && phrases.length > 0) {
      ctx.save();
      for (let i = 0; i < phrases.length; i++) {
        const p = phrases[i];
        if (p.end_sec < winStart || p.start_sec > winEnd) continue;
        const yBot = clamp(strikeY - (p.start_sec - curSec) * pxPerSec, 0, strikeY);
        const yTop = clamp(strikeY - (p.end_sec - curSec) * pxPerSec, 0, strikeY);
        ctx.fillStyle = 'rgba(110, 232, 202, 0.045)';
        ctx.fillRect(padX * 0.5, yTop, w - padX, Math.max(1, yBot - yTop));
      }
      ctx.restore();
    }

    // Vertical semitone pitch guide lines.
    ctx.save();
    ctx.font = `500 10px ${this.theme.fontMono}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let m = this.minMidi; m <= this.maxMidi; m++) {
      const x = midiToX(m);
      const pc = ((m % 12) + 12) % 12;
      const isC = pc === 0;
      const isNatural = !BLACK_SEMITONES.has(pc);
      ctx.strokeStyle = isC
        ? 'rgba(110, 232, 202, 0.22)'
        : isNatural
          ? 'rgba(244, 238, 225, 0.06)'
          : 'rgba(244, 238, 225, 0.025)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Math.round(x) + 0.5, 0);
      ctx.lineTo(Math.round(x) + 0.5, strikeY);
      ctx.stroke();

      if (isC || (midiSpan <= 24 && (pc === 4 || pc === 7 || pc === 9))) {
        ctx.fillStyle = isC ? 'rgba(110, 232, 202, 0.65)' : 'rgba(244, 238, 225, 0.3)';
        ctx.fillText(midiName(m), x, 6);
      }
    }
    ctx.restore();

    this.drawBeatGrid(ctx, w, strikeY, curSec, winStart, winEnd, lookAhead);

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, w, strikeY);
    ctx.clip();

    const notes = this.activeNotes;
    const startIdx = this.findVisibleStartIndex(winStart);
    let currentVocal: { midi: number; noteName: string; cents: number; color: string } | null = null;

    for (let i = startIdx; i < notes.length; i++) {
      const n = notes[i];
      if (n.startSec > winEnd) break;
      if (n.endSec < winStart) continue;

      const cx = midiToX(n.midi);
      const yBot = strikeY - (n.startSec - curSec) * pxPerSec;
      const yTop = strikeY - (n.endSec - curSec) * pxPerSec;
      const rawH = yBot - yTop;
      const tileH = Math.max(16, rawH - 1.5);
      const drawY = rawH < 18 ? yBot - tileH : yTop + 0.75;
      const drawX = cx - laneW * 0.5;
      const color = n.instrument === 'vocals' ? ROLL_COLORS.vocals : ROLL_COLORS[n.instrument];
      const isActive = n.startSec <= curSec && n.endSec >= curSec;
      const dur = Math.max(0.01, n.endSec - n.startSec);

      if (isActive) {
        const progress = clamp((curSec - n.startSec) / dur, 0, 1);
        const cents = n.pitchBends?.length ? bendAtProgress(n.pitchBends, progress, n.startSec, n.endSec) : 0;
        currentVocal = { midi: n.midi, noteName: n.noteName, cents, color };

        ctx.save();
        if (!prefersReducedMotion()) {
          ctx.shadowColor = color;
          ctx.shadowBlur = 18;
        }
        ctx.fillStyle = color;
        roundRectPath(ctx, drawX, drawY, laneW, tileH, Math.min(8, laneW * 0.4));
        ctx.fill();
        ctx.restore();
      }

      const grad = ctx.createLinearGradient(0, drawY, 0, drawY + tileH);
      grad.addColorStop(0, isActive ? liftHex(color, 0.35) : rgba(color, 0.88));
      grad.addColorStop(1, isActive ? color : rgba(color, 0.62));
      ctx.fillStyle = grad;
      roundRectPath(ctx, drawX, drawY, laneW, tileH, Math.min(8, laneW * 0.4));
      ctx.fill();

      ctx.strokeStyle = isActive ? this.theme.paper : 'rgba(10, 10, 12, 0.55)';
      ctx.lineWidth = isActive ? 1.5 : 1;
      ctx.stroke();

      // Continuous pitch-bend contour ribbon across the tile.
      if (n.pitchBends && n.pitchBends.length > 0 && tileH >= 14) {
        const steps = Math.max(6, Math.min(28, Math.round(tileH / 5)));
        ctx.save();
        ctx.beginPath();
        for (let s = 0; s <= steps; s++) {
          const p = s / steps;
          const cents = bendAtProgress(n.pitchBends, p, n.startSec, n.endSec);
          const x = midiToX(n.midi + cents / 100);
          const y = drawY + tileH - p * tileH;
          if (s === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = isActive ? this.theme.paper : rgba(this.theme.paper, 0.82);
        ctx.lineWidth = isActive ? 2.2 : 1.6;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.stroke();
        ctx.restore();
      }

      // Note name badge.
      if (tileH >= 20) {
        ctx.save();
        ctx.font = `700 10px ${this.theme.fontMono}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillStyle = isLightColor(color) ? 'rgba(20, 18, 14, 0.88)' : this.theme.paper;
        drawFittedText(ctx, n.noteName, cx, drawY + tileH - 3, laneW - 2);
        ctx.restore();
      }
    }

    // Live vocal pitch trail guide.
    if (this.liveMidi !== null) {
      const lx = midiToX(this.liveMidi);
      ctx.strokeStyle = 'rgba(244, 238, 225, 0.4)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(lx, 0);
      ctx.lineTo(lx, strikeY);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.restore();

    // Bottom pitch target strip.
    const stripH = h - strikeY;
    const stripGrad = ctx.createLinearGradient(0, strikeY, 0, h);
    stripGrad.addColorStop(0, '#201e1a');
    stripGrad.addColorStop(1, '#111113');
    ctx.fillStyle = stripGrad;
    ctx.fillRect(0, strikeY, w, stripH);

    ctx.fillStyle = 'rgba(110, 232, 202, 0.45)';
    ctx.fillRect(0, strikeY - 1, w, 2);

    // Subtle pitch rail tick marks across bottom strip.
    const railY = strikeY + stripH * 0.5;
    ctx.strokeStyle = 'rgba(244, 238, 225, 0.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX, railY);
    ctx.lineTo(w - padX, railY);
    ctx.stroke();

    for (let m = this.minMidi; m <= this.maxMidi; m++) {
      const x = midiToX(m);
      const isC = ((m % 12) + 12) % 12 === 0;
      ctx.strokeStyle = isC ? 'rgba(110, 232, 202, 0.48)' : 'rgba(244, 238, 225, 0.14)';
      ctx.beginPath();
      ctx.moveTo(x, railY - (isC ? 7 : 4));
      ctx.lineTo(x, railY + (isC ? 7 : 4));
      ctx.stroke();
    }

    if (currentVocal) {
      const tx = midiToX(currentVocal.midi + currentVocal.cents / 100);
      ctx.save();
      ctx.shadowColor = currentVocal.color;
      ctx.shadowBlur = 16;
      ctx.fillStyle = currentVocal.color;
      ctx.beginPath();
      ctx.arc(tx, railY, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      ctx.strokeStyle = '#f4eee1';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(tx, railY, 10, 0, Math.PI * 2);
      ctx.stroke();

      ctx.font = `700 10px ${this.theme.fontMono}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = '#14120e';
      ctx.fillText(currentVocal.noteName, tx, railY + 0.5);
    }

    if (this.liveMidi !== null) {
      const lx = midiToX(this.liveMidi);
      ctx.save();
      ctx.shadowColor = '#f4eee1';
      ctx.shadowBlur = 12;
      ctx.fillStyle = '#f4eee1';
      ctx.beginPath();
      ctx.arc(lx, railY, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  private renderEmptyOverlay(ctx: CanvasRenderingContext2D, w: number, strikeY: number): void {
    const cy = Math.round(strikeY * 0.5);
    const message =
      this.allNotes.length === 0
        ? EMPTY_MESSAGE
        : `No ${modeDisplayLabel(this.mode)} notes detected in this track`;
    ctx.save();
    ctx.font = `500 13px ${this.theme.fontSans}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    const pillW = Math.min(w - 32, ctx.measureText(message).width + 36);
    const pillH = 38;
    ctx.fillStyle = rgba(this.theme.bg, 0.86);
    ctx.strokeStyle = rgba(this.theme.paper, 0.16);
    ctx.lineWidth = 1;
    roundRectPath(ctx, (w - pillW) * 0.5, cy - pillH * 0.5, pillW, pillH, 19);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = rgba(this.theme.paper, 0.82);
    drawFittedText(ctx, message, w * 0.5, cy + 0.5, pillW - 20);
    ctx.restore();
  }
}

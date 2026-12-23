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
  noteName: string;
  stringNumber?: number;
  fret?: number;
  pitchBends?: PitchBendPoint[];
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

function parseHex(hex: string): ColorRgb {
  const clean = hex.startsWith('#') ? hex.slice(1) : hex;
  const full =
    clean.length === 3
      ? `${clean[0]}${clean[0]}${clean[1]}${clean[1]}${clean[2]}${clean[2]}`
      : clean;
  const num = parseInt(full, 16);
  return {
    r: (num >> 16) & 255,
    g: (num >> 8) & 255,
    b: num & 255,
  };
}

function rgba(hex: string, alpha: number): string {
  const { r, g, b } = parseHex(hex);
  return `rgba(${r},${g},${b},${clamp(alpha, 0, 1).toFixed(3)})`;
}

function shadeHex(hex: string, factor: number): string {
  const { r, g, b } = parseHex(hex);
  const f = Math.max(0, factor);
  const nr = Math.round(clamp(r * f, 0, 255));
  const ng = Math.round(clamp(g * f, 0, 255));
  const nb = Math.round(clamp(b * f, 0, 255));
  return `rgb(${nr},${ng},${nb})`;
}

function liftHex(hex: string, amount: number): string {
  const { r, g, b } = parseHex(hex);
  const a = clamp(amount, 0, 1);
  const nr = Math.round(r + (255 - r) * a);
  const ng = Math.round(g + (255 - g) * a);
  const nb = Math.round(b + (255 - b) * a);
  return `rgb(${nr},${ng},${nb})`;
}

function isLightColor(hex: string): boolean {
  const { r, g, b } = parseHex(hex);
  return (r * 0.299 + g * 0.587 + b * 0.114) / 255 > 0.62;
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

function solveFretPosition(
  midi: number,
  openMidi: number[],
  capo: number,
  maxFret = 22,
  occupied?: Set<number>,
): { stringNumber: number; fret: number } | null {
  let best: { stringNumber: number; fret: number; score: number } | null = null;
  for (let i = 0; i < openMidi.length; i++) {
    const fret = midi - openMidi[i];
    if (fret < 0 || fret > maxFret) continue;
    const stringNumber = i + 1;
    const belowCapoPenalty = capo > 0 && fret < capo ? 100 : 0;
    const occupiedPenalty = occupied?.has(stringNumber) ? 35 : 0;
    const openBonus = fret === 0 || (capo > 0 && fret === capo) ? -1.5 : 0;
    const relFret = capo > 0 && fret >= capo ? fret - capo : fret;
    const score = belowCapoPenalty + occupiedPenalty + relFret + openBonus + i * 0.08;
    if (!best || score < best.score) {
      best = { stringNumber, fret, score };
    }
  }
  return best ? { stringNumber: best.stringNumber, fret: best.fret } : null;
}

function bendAtProgress(bends: PitchBendPoint[], progress: number, durationSec: number): number {
  if (bends.length === 0) return 0;
  if (bends.length === 1) return Number(bends[0].cents) || 0;
  const firstTime = bends[0].time_sec;
  const lastTime = bends[bends.length - 1].time_sec;
  if (
    firstTime !== undefined &&
    lastTime !== undefined &&
    lastTime > firstTime &&
    durationSec > 0
  ) {
    const targetTime = firstTime + progress * (lastTime - firstTime);
    for (let i = 1; i < bends.length; i++) {
      const t0 = bends[i - 1].time_sec ?? firstTime;
      const t1 = bends[i].time_sec ?? lastTime;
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
  private capo = 0;
  private lookAheadSec = 3.2;
  private liveMidi: number | null = null;

  private allNotes: RollNote[] = [];
  private activeNotes: RollNote[] = [];
  private prefixMaxEnd = new Float64Array(0);
  private minMidi = DEFAULT_MIN_MIDI;
  private maxMidi = DEFAULT_MAX_MIDI;
  private keyRects: KeyRect[] = [];
  private keyFlashUntil = new Map<number, number>();
  private scoreMatchesModeTuning = false;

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

  setMode(mode: RollMode): void {
    if (this.mode === mode) return;
    this.mode = mode;
    this.rebuildActiveNotes();
    this.requestRender();
  }

  setCapo(capo: number): void {
    const next = Math.max(0, Math.min(12, Math.round(Number(capo) || 0)));
    if (this.capo === next) return;
    this.capo = next;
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
          let bestDelta = 0.14;
          for (let i = 0; i < candidates.length; i++) {
            const c = candidates[i];
            if (c.used) continue;
            const dt = Math.abs(c.startSec - startSec);
            if (dt <= bestDelta) {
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
    let filtered: RollNote[];

    if (mode === 'all') {
      filtered = this.allNotes;
    } else if (mode === 'piano') {
      const exact = this.allNotes.filter((n) => n.instrument === 'piano');
      filtered = exact.length > 0 ? exact : this.allNotes;
    } else if (mode === 'vocals') {
      const exact = this.allNotes.filter((n) => n.instrument === 'vocals');
      filtered = exact.length > 0 ? exact : this.allNotes;
    } else if (mode === 'guitar' || mode === 'dropd') {
      const exact = this.allNotes.filter(
        (n) => n.instrument === 'guitar' || n.instrument === 'dropd',
      );
      filtered = exact.length > 0 ? exact : this.allNotes;
    } else {
      const exact = this.allNotes.filter((n) => n.instrument === mode);
      filtered = exact.length > 0 ? exact : this.allNotes;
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

    if (this.isFretboardMode() && this.score) {
      const preset = TUNING_PRESETS[mode as 'guitar' | 'dropd' | 'bass' | 'ukulele'];
      this.scoreMatchesModeTuning = tuningsMatch(this.score.open_midi ?? [], preset.openMidi);
    } else {
      this.scoreMatchesModeTuning = false;
    }

    this.recomputePitchRange();
    this.rebuildKeyLayout();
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

    // Pad by ~3 semitones and snap to comfortable C..B octave bounds.
    let snappedLo = Math.floor((lo - 3) / 12) * 12;
    let snappedHi = Math.ceil((hi + 3) / 12) * 12 - 1;
    if (snappedHi - snappedLo < 24) {
      const mid = Math.round((lo + hi) * 0.5);
      snappedLo = Math.floor((mid - 14) / 12) * 12;
      snappedHi = snappedLo + 35;
    }
    if (snappedHi - snappedLo > 60) {
      // Keep keys wide and legible on huge-range orchestral scores.
      snappedLo = clamp(Math.floor((lo - 1) / 12) * 12, MIN_CLAMP_MIDI, MAX_CLAMP_MIDI - 24);
      snappedHi = clamp(Math.ceil((hi + 1) / 12) * 12 - 1, snappedLo + 24, MAX_CLAMP_MIDI);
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

    if ((this.mode === 'all' || this.mode === 'piano') && y >= strikeY) {
      const midi = this.hitTestPianoKey(x, y);
      if (midi !== null) {
        this.keyFlashUntil.set(midi, performance.now() + KEY_FLASH_MS);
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
    if ((this.mode === 'all' || this.mode === 'piano') && y >= strikeY) {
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

    const w = this.width;
    const h = this.height;
    const curSec = this.getCurrentSec(nowMs);
    const strikeY = this.getStrikeY();
    const lookAhead = this.lookAheadSec;
    const winStart = curSec - PAST_WINDOW_SEC;
    const winEnd = curSec + lookAhead;

    // Deep graphite studio backdrop.
    const bgGrad = ctx.createLinearGradient(0, 0, 0, strikeY);
    bgGrad.addColorStop(0, '#0e0e10');
    bgGrad.addColorStop(0.65, '#131316');
    bgGrad.addColorStop(1, '#19191d');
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
    ctx.font = '500 10px "IBM Plex Mono", ui-monospace, monospace';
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
    const keyByMidi = new Map<number, KeyRect>();
    for (let i = 0; i < this.keyRects.length; i++) {
      keyByMidi.set(this.keyRects[i].midi, this.keyRects[i]);
    }

    // Subtle column shading for black-key lanes and octave C lines.
    ctx.save();
    for (let i = 0; i < this.keyRects.length; i++) {
      const kr = this.keyRects[i];
      if (!kr.isBlack) continue;
      ctx.fillStyle = 'rgba(0, 0, 0, 0.22)';
      ctx.fillRect(kr.x, 0, kr.w, strikeY);
    }

    ctx.font = '500 10px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textBaseline = 'top';
    for (let m = this.minMidi; m <= this.maxMidi; m++) {
      if (((m % 12) + 12) % 12 !== 0) continue;
      const kr = keyByMidi.get(m);
      if (!kr) continue;
      const lx = Math.round(kr.x) + 0.5;
      ctx.strokeStyle = 'rgba(244, 238, 225, 0.08)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(lx, 0);
      ctx.lineTo(lx, strikeY);
      ctx.stroke();

      ctx.fillStyle = 'rgba(244, 238, 225, 0.26)';
      ctx.fillText(midiName(m), lx + 4, 6);
    }
    ctx.restore();

    this.drawBeatGrid(ctx, w, strikeY, curSec, winStart, winEnd, lookAhead);

    // Clip falling tiles to the lane area above the keyboard.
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

        const kr = keyByMidi.get(n.midi);
        if (!kr) continue;

        const yBottom = strikeY - (n.startSec - curSec) * pxPerSec;
        const yTop = strikeY - (n.endSec - curSec) * pxPerSec;
        const rawH = yBottom - yTop;
        const tileH = Math.max(10, rawH - 1.5);
        const drawY = rawH < 12 ? yBottom - tileH : yTop + 0.75;
        const padX = drawBlack ? 1 : 1.5;
        const tileX = kr.x + padX;
        const tileW = Math.max(4, kr.w - padX * 2);

        const baseColor = ROLL_COLORS[n.instrument];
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

        if (isActive) {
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
          ? rgba('#f4eee1', 0.82)
          : 'rgba(10, 10, 12, 0.65)';
        ctx.lineWidth = isActive ? 1.4 : 1;
        ctx.stroke();

        // Subtle curved bend spine inside tile when pitch bends are present.
        if (hasSignificantBend(n.pitchBends) && n.pitchBends && tileH >= 16) {
          const dur = Math.max(0.01, n.endSec - n.startSec);
          const steps = Math.max(4, Math.min(18, Math.round(tileH / 6)));
          ctx.save();
          ctx.beginPath();
          for (let s = 0; s <= steps; s++) {
            const p = s / steps;
            const cents = bendAtProgress(n.pitchBends, p, dur);
            const offset = clamp((cents / 200) * (tileW * 0.45), -tileW * 0.44, tileW * 0.44);
            const px = tileX + tileW * 0.5 + offset;
            const py = drawY + tileH - p * tileH;
            if (s === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.strokeStyle = isActive ? '#f4eee1' : 'rgba(244, 238, 225, 0.72)';
          ctx.lineWidth = 1.6;
          ctx.lineCap = 'round';
          ctx.stroke();
          ctx.restore();
        }

        // Tiny floating note label on taller tiles.
        if (tileH >= 22 && tileW >= 18) {
          ctx.save();
          ctx.font = '600 11px "IBM Plex Mono", ui-monospace, monospace';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'bottom';
          ctx.fillStyle = isLightColor(baseColor)
            ? 'rgba(20, 18, 14, 0.82)'
            : 'rgba(244, 238, 225, 0.9)';
          ctx.fillText(n.noteName, tileX + tileW * 0.5, drawY + tileH - 4);
          ctx.restore();
        }
      }
    }

    // Soft upward strike-line bloom for currently sounding keys.
    for (const [midi, info] of activeKeys) {
      const kr = keyByMidi.get(midi);
      if (!kr) continue;
      const cx = kr.x + kr.w * 0.5;
      const rad = Math.max(16, kr.w * 1.15);
      const bloom = ctx.createRadialGradient(cx, strikeY, 1, cx, strikeY, rad);
      bloom.addColorStop(0, rgba(info.color, 0.65));
      bloom.addColorStop(0.5, rgba(info.color, 0.22));
      bloom.addColorStop(1, rgba(info.color, 0));
      ctx.fillStyle = bloom;
      ctx.fillRect(cx - rad, strikeY - rad, rad * 2, rad);
    }

    if (this.liveMidi !== null) {
      const kr = keyByMidi.get(this.liveMidi);
      if (kr) {
        const cx = kr.x + kr.w * 0.5;
        const grad = ctx.createLinearGradient(0, 0, 0, strikeY);
        grad.addColorStop(0, 'rgba(110, 232, 202, 0)');
        grad.addColorStop(0.75, 'rgba(110, 232, 202, 0.08)');
        grad.addColorStop(1, 'rgba(110, 232, 202, 0.28)');
        ctx.fillStyle = grad;
        ctx.fillRect(kr.x, 0, kr.w, strikeY);

        const glow = ctx.createRadialGradient(cx, strikeY, 2, cx, strikeY, Math.max(18, kr.w * 1.2));
        glow.addColorStop(0, 'rgba(244, 238, 225, 0.6)');
        glow.addColorStop(0.5, 'rgba(110, 232, 202, 0.25)');
        glow.addColorStop(1, 'rgba(110, 232, 202, 0)');
        ctx.fillStyle = glow;
        ctx.fillRect(cx - kr.w * 1.2, strikeY - kr.w * 1.2, kr.w * 2.4, kr.w * 1.2);
      }
    }

    ctx.restore();

    // Crisp strike line accent bar above the keyboard.
    const strikeGrad = ctx.createLinearGradient(0, strikeY - 2, 0, strikeY + 2);
    strikeGrad.addColorStop(0, 'rgba(110, 232, 202, 0.16)');
    strikeGrad.addColorStop(0.5, 'rgba(244, 238, 225, 0.55)');
    strikeGrad.addColorStop(1, 'rgba(20, 20, 21, 0.9)');
    ctx.fillStyle = strikeGrad;
    ctx.fillRect(0, strikeY - 2, w, 4);

    // Draw ivory parchment white keys first, then ebony black keys.
    this.renderPianoKeyboard(ctx, h, activeKeys, nowMs);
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

      // Label C keys for effortless orientation.
      if (((kr.midi % 12) + 12) % 12 === 0 && kr.w >= 12) {
        ctx.save();
        ctx.font = '600 11px "IBM Plex Mono", ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillStyle = active
          ? isLightColor(active.color)
            ? 'rgba(20, 18, 14, 0.85)'
            : 'rgba(244, 238, 225, 0.95)'
          : '#6b6152';
        ctx.fillText(midiName(kr.midi), kr.x + kr.w * 0.5, kr.y + kr.h - 6);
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
    const mode = this.mode as 'guitar' | 'dropd' | 'bass' | 'ukulele';
    const preset = TUNING_PRESETS[mode];
    const numStrings = preset.openMidi.length;
    const marginX = clamp(Math.round(w * 0.1), 24, 96);
    const boardW = Math.max(120, w - marginX * 2);
    const laneW = boardW / numStrings;
    const nutH = h - strikeY;

    // Slight warm fretboard wooden-graphite panel tint.
    const boardGrad = ctx.createLinearGradient(marginX, 0, marginX + boardW, 0);
    boardGrad.addColorStop(0, '#121215');
    boardGrad.addColorStop(0.5, '#191817');
    boardGrad.addColorStop(1, '#121215');
    ctx.fillStyle = boardGrad;
    ctx.fillRect(marginX, 0, boardW, strikeY);

    // Side rails.
    ctx.fillStyle = 'rgba(244, 238, 225, 0.12)';
    ctx.fillRect(marginX, 0, 1, strikeY);
    ctx.fillRect(marginX + boardW - 1, 0, 1, strikeY);

    this.drawBeatGrid(ctx, w, strikeY, curSec, winStart, winEnd, lookAhead);

    // Determine visible notes and active string lanes first so wires glow when struck.
    const pxPerSec = strikeY / lookAhead;
    const startIdx = this.findVisibleStartIndex(winStart);
    const notes = this.activeNotes;
    const activeLanes = new Map<number, { color: string; fret: number; oob: boolean }>();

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
      dur: number;
    }

    const tiles: VisibleFretTile[] = [];
    const chordOccupied = new Set<number>();
    let chordAnchorSec = -1;
    for (let i = startIdx; i < notes.length; i++) {
      const n = notes[i];
      if (n.startSec > winEnd) break;
      if (n.endSec < winStart) continue;

      if (Math.abs(n.startSec - chordAnchorSec) > 0.04) {
        chordOccupied.clear();
        chordAnchorSec = n.startSec;
      }

      let stringNumber: number;
      let fret: number;
      if (
        this.scoreMatchesModeTuning &&
        n.stringNumber !== undefined &&
        n.fret !== undefined &&
        n.stringNumber >= 1 &&
        n.stringNumber <= numStrings
      ) {
        stringNumber = n.stringNumber;
        fret = n.fret;
      } else {
        const solved = solveFretPosition(
          n.midi,
          preset.openMidi,
          this.capo,
          22,
          chordOccupied,
        );
        if (!solved) continue;
        stringNumber = solved.stringNumber;
        fret = solved.fret;
      }
      chordOccupied.add(stringNumber);

      const lane = numStrings - stringNumber; // Left = low string, Right = high string.
      const dispFret = fret - this.capo;
      const oob = dispFret < 0;
      const isActive = n.startSec <= curSec && n.endSec >= curSec;
      const color = oob ? '#c94b45' : mode === 'guitar' || mode === 'dropd' ? ROLL_COLORS[n.instrument] : preset.color;

      if (isActive) {
        activeLanes.set(lane, { color, fret: dispFret, oob });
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
        dur: Math.max(0.01, n.endSec - n.startSec),
      });
    }

    // String wires (gauge tapers from thick low string on left to thin high string on right).
    for (let lane = 0; lane < numStrings; lane++) {
      const cx = marginX + (lane + 0.5) * laneW;
      const active = activeLanes.get(lane);
      const gauge = 1.2 + ((numStrings - 1 - lane) / Math.max(1, numStrings - 1)) * 2.2;

      if (active) {
        ctx.save();
        ctx.shadowColor = active.color;
        ctx.shadowBlur = 10;
        ctx.strokeStyle = liftHex(active.color, 0.3);
        ctx.lineWidth = gauge + 0.8;
        ctx.beginPath();
        ctx.moveTo(cx, 0);
        ctx.lineTo(cx, strikeY);
        ctx.stroke();
        ctx.restore();
      } else {
        ctx.strokeStyle = lane < Math.ceil(numStrings * 0.5)
          ? 'rgba(201, 154, 108, 0.24)'
          : 'rgba(244, 238, 225, 0.16)';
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

    const tileMaxW = Math.min(laneW - 10, 62);
    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      const cx = marginX + (t.lane + 0.5) * laneW;
      const tileW = Math.max(24, tileMaxW);
      const rawH = t.yBottom - t.yTop;
      const tileH = Math.max(22, rawH - 2);
      const drawY = rawH < 24 ? t.yBottom - tileH : t.yTop + 1;
      const drawX = cx - tileW * 0.5;

      const velBright = 0.76 + t.velocity * 0.3;
      if (t.isActive) {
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

      ctx.strokeStyle = t.isActive ? rgba('#f4eee1', 0.9) : 'rgba(10, 10, 12, 0.72)';
      ctx.lineWidth = t.isActive ? 1.6 : 1;
      ctx.stroke();

      // Subtle bend line inside sustained tiles.
      if (hasSignificantBend(t.bends) && t.bends && tileH >= 34) {
        const steps = Math.max(4, Math.min(16, Math.round(tileH / 7)));
        ctx.save();
        ctx.beginPath();
        for (let s = 0; s <= steps; s++) {
          const p = s / steps;
          const cents = bendAtProgress(t.bends, p, t.dur);
          const ox = clamp((cents / 200) * (tileW * 0.36), -tileW * 0.36, tileW * 0.36);
          const px = cx + ox;
          const py = drawY + tileH - 22 - p * Math.max(8, tileH - 28);
          if (s === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = 'rgba(244, 238, 225, 0.85)';
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
      }

      // Crisp bold fret badge anchored near the leading (bottom) edge of the tile.
      const badgeY = drawY + tileH - 11;
      ctx.save();
      ctx.font = '700 12px "IBM Plex Mono", ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = isLightColor(t.color) && !t.oob ? '#14120e' : '#f4eee1';
      ctx.fillText(String(t.dispFret), cx, badgeY);
      ctx.restore();
    }

    // Upward strike sparks on active lanes.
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

    ctx.restore();

    // Bottom bone/graphite nut bar with tuning labels and active indicators.
    const nutGrad = ctx.createLinearGradient(0, strikeY, 0, h);
    nutGrad.addColorStop(0, '#222120');
    nutGrad.addColorStop(0.14, '#18181b');
    nutGrad.addColorStop(1, '#111419');
    ctx.fillStyle = nutGrad;
    ctx.fillRect(0, strikeY, w, nutH);

    // Top nut line (parchment bone accent).
    ctx.fillStyle = 'rgba(244, 238, 225, 0.42)';
    ctx.fillRect(marginX, strikeY - 1.5, boardW, 3);

    for (let lane = 0; lane < numStrings; lane++) {
      const cx = marginX + (lane + 0.5) * laneW;
      const cy = strikeY + nutH * 0.52;
      const active = activeLanes.get(lane);
      const pegR = clamp(Math.round(Math.min(laneW * 0.24, 17)), 12, 17);

      if (active) {
        ctx.save();
        ctx.shadowColor = active.color;
        ctx.shadowBlur = 14;
        ctx.fillStyle = active.color;
        ctx.beginPath();
        ctx.arc(cx, cy, pegR, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        ctx.strokeStyle = '#f4eee1';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(cx, cy, pegR, 0, Math.PI * 2);
        ctx.stroke();

        ctx.font = '700 11px "IBM Plex Mono", ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = isLightColor(active.color) && !active.oob ? '#14120e' : '#f4eee1';
        ctx.fillText(String(active.fret), cx, cy + 0.5);
      } else {
        ctx.fillStyle = '#202024';
        ctx.strokeStyle = 'rgba(244, 238, 225, 0.2)';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(cx, cy, pegR, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.font = '600 12px "IBM Plex Mono", ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = '#d8d0c0';
        ctx.fillText(preset.labels[lane], cx, cy + 0.5);
      }
    }

    if (this.capo > 0) {
      const label = `CAPO ${this.capo}`;
      ctx.save();
      ctx.font = '600 10px "IBM Plex Mono", ui-monospace, monospace';
      const tw = ctx.measureText(label).width + 14;
      const bx = w - tw - 12;
      const by = 10;
      ctx.fillStyle = 'rgba(110, 232, 202, 0.16)';
      ctx.strokeStyle = 'rgba(110, 232, 202, 0.55)';
      ctx.lineWidth = 1;
      roundRectPath(ctx, bx, by, tw, 20, 10);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#6ee8ca';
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
    ctx.font = '500 10px "IBM Plex Mono", ui-monospace, monospace';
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
        const cents = n.pitchBends?.length ? bendAtProgress(n.pitchBends, progress, dur) : 0;
        currentVocal = { midi: n.midi, noteName: n.noteName, cents, color };

        ctx.save();
        ctx.shadowColor = color;
        ctx.shadowBlur = 18;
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

      ctx.strokeStyle = isActive ? '#f4eee1' : 'rgba(10, 10, 12, 0.55)';
      ctx.lineWidth = isActive ? 1.5 : 1;
      ctx.stroke();

      // Continuous pitch-bend contour ribbon across the tile.
      if (n.pitchBends && n.pitchBends.length > 0 && tileH >= 14) {
        const steps = Math.max(6, Math.min(28, Math.round(tileH / 5)));
        ctx.save();
        ctx.beginPath();
        for (let s = 0; s <= steps; s++) {
          const p = s / steps;
          const cents = bendAtProgress(n.pitchBends, p, dur);
          const x = midiToX(n.midi + cents / 100);
          const y = drawY + tileH - p * tileH;
          if (s === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = isActive ? '#f4eee1' : 'rgba(244, 238, 225, 0.82)';
        ctx.lineWidth = isActive ? 2.2 : 1.6;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.stroke();
        ctx.restore();
      }

      // Note name badge.
      if (tileH >= 20) {
        ctx.save();
        ctx.font = '700 10px "IBM Plex Mono", ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillStyle = isLightColor(color) ? 'rgba(20, 18, 14, 0.88)' : '#f4eee1';
        ctx.fillText(n.noteName, cx, drawY + tileH - 3);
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

      ctx.font = '700 10px "IBM Plex Mono", ui-monospace, monospace';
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
    ctx.save();
    ctx.font = '500 13px "IBM Plex Sans", system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    const pillW = Math.min(w - 32, ctx.measureText(EMPTY_MESSAGE).width + 36);
    const pillH = 38;
    ctx.fillStyle = 'rgba(20, 20, 22, 0.78)';
    ctx.strokeStyle = 'rgba(244, 238, 225, 0.14)';
    ctx.lineWidth = 1;
    roundRectPath(ctx, (w - pillW) * 0.5, cy - pillH * 0.5, pillW, pillH, 19);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = 'rgba(244, 238, 225, 0.76)';
    ctx.fillText(EMPTY_MESSAGE, w * 0.5, cy + 0.5);
    ctx.restore();
  }
}

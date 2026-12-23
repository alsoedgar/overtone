import type { KeyInfo, PitchBendPoint, ScoreData, TabNote } from './types';

const BEND_THRESHOLD_CENTS = 35;
const BEND_MATCH_MAX_SEC = 0.14;

const SHARP_NAMES = ['c', 'c#', 'd', 'd#', 'e', 'f', 'f#', 'g', 'g#', 'a', 'a#', 'b'] as const;
const FLAT_NAMES = ['c', 'db', 'd', 'eb', 'e', 'f', 'gb', 'g', 'ab', 'a', 'bb', 'b'] as const;

const FIFTHS_TO_MAJOR_KEY: Record<number, string> = {
  '-7': 'Cb', '-6': 'Gb', '-5': 'Db', '-4': 'Ab', '-3': 'Eb', '-2': 'Bb',
  '-1': 'F', '0': 'C', '1': 'G', '2': 'D', '3': 'A', '4': 'E',
  '5': 'B', '6': 'F#', '7': 'C#',
};

const FIFTHS_TO_MINOR_KEY: Record<number, string> = {
  '-7': 'Abm', '-6': 'Ebm', '-5': 'Bbm', '-4': 'Fm', '-3': 'Cm', '-2': 'Gm',
  '-1': 'Dm', '0': 'Am', '1': 'Em', '2': 'Bm', '3': 'F#m', '4': 'C#m',
  '5': 'G#m', '6': 'D#m', '7': 'A#m',
};

export interface ResolvedKeySpec {
  keySpec: string;
  useFlats: boolean;
  fifths: number;
  isMinor: boolean;
}

export function resolveKeySpec(key: KeyInfo | null | undefined): ResolvedKeySpec {
  const fifths = Math.max(-7, Math.min(7, Math.round(key?.fifths ?? 0)));
  const isMinor = Boolean(key?.is_minor);
  const table = isMinor ? FIFTHS_TO_MINOR_KEY : FIFTHS_TO_MAJOR_KEY;
  return {
    keySpec: table[fifths] ?? (isMinor ? 'Am' : 'C'),
    useFlats: fifths < 0,
    fifths,
    isMinor,
  };
}

export interface InstrumentTransposition {
  clef: 'treble' | 'bass';
  octaveShift: number;
  subClef8vb: boolean;
  isBass: boolean;
  isGuitar: boolean;
  isUke: boolean;
}

export function getInstrumentTransposition(score: Pick<ScoreData, 'tuning_name' | 'open_midi' | 'notes'>): InstrumentTransposition {
  const tuning = (score.tuning_name ?? '').toLowerCase();
  const open = score.open_midi ?? [];
  const isBass =
    tuning.includes('bass') ||
    (open.length === 4 && (open[0] ?? 64) < 52);
  if (isBass) {
    return {
      clef: 'bass',
      octaveShift: 12,
      subClef8vb: true,
      isBass: true,
      isGuitar: false,
      isUke: false,
    };
  }
  const isUke =
    tuning.includes('ukulele') ||
    tuning.includes('uke') ||
    (open.length === 4 && (open[3] ?? 0) > (open[2] ?? 0));
  if (isUke) {
    return {
      clef: 'treble',
      octaveShift: 0,
      subClef8vb: false,
      isBass: false,
      isGuitar: false,
      isUke: true,
    };
  }
  const isGuitar =
    tuning.includes('guitar') ||
    tuning.includes('drop d') ||
    tuning.includes('dropd') ||
    open.length === 6;
  if (isGuitar) {
    return {
      clef: 'treble',
      octaveShift: 12,
      subClef8vb: true,
      isBass: false,
      isGuitar: true,
      isUke: false,
    };
  }
  // Piano, vocals, or unspecified concert-pitch instruments.
  return {
    clef: 'treble',
    octaveShift: 0,
    subClef8vb: false,
    isBass: false,
    isGuitar: false,
    isUke: false,
  };
}

export function spellMidiPitch(
  midi: number,
  useFlats: boolean,
): { letter: string; acc?: '#' | 'b'; octave: number; vfKey: string; display: string } {
  const pc = ((Math.round(midi) % 12) + 12) % 12;
  const octave = Math.floor(Math.round(midi) / 12) - 1;
  const raw = useFlats ? FLAT_NAMES[pc] : SHARP_NAMES[pc];
  const letter = raw[0];
  const acc = raw.length > 1 ? (raw[1] as '#' | 'b') : undefined;
  return {
    letter,
    acc,
    octave,
    vfKey: `${raw}/${octave}`,
    display: `${letter.toUpperCase()}${acc === 'b' ? '♭' : acc === '#' ? '♯' : ''}${octave}`,
  };
}

export interface DottedDuration {
  code: string;
  base: string;
  dots: number;
  ticks: number;
}

export function pickDottedDuration(ticks: number, divisions: number): DottedDuration {
  const div = Math.max(1, divisions);
  const candidates: Array<{ code: string; base: string; dots: number; mult: number }> = [
    { code: 'w', base: 'w', dots: 0, mult: 4.0 },
    { code: 'hd', base: 'h', dots: 1, mult: 3.0 },
    { code: 'h', base: 'h', dots: 0, mult: 2.0 },
    { code: 'qd', base: 'q', dots: 1, mult: 1.5 },
    { code: 'q', base: 'q', dots: 0, mult: 1.0 },
    { code: '8d', base: '8', dots: 1, mult: 0.75 },
    { code: '8', base: '8', dots: 0, mult: 0.5 },
    { code: '16d', base: '16', dots: 1, mult: 0.375 },
    { code: '16', base: '16', dots: 0, mult: 0.25 },
  ];
  const ratio = Math.max(0.125, ticks / div);
  let best = candidates[candidates.length - 1];
  let bestDist = Infinity;
  for (const c of candidates) {
    // Log-space distance matches musical proportionality between dotted and straight values.
    const dist = Math.abs(Math.log2(ratio / c.mult));
    if (dist < bestDist) {
      bestDist = dist;
      best = c;
    }
  }
  return {
    code: best.code,
    base: best.base,
    dots: best.dots,
    ticks: Math.max(1, Math.round(best.mult * div)),
  };
}

export function decomposeRestTicks(gapTicks: number, divisions: number): DottedDuration[] {
  const div = Math.max(1, divisions);
  const table: Array<{ code: string; base: string; dots: number; mult: number }> = [
    { code: 'w', base: 'w', dots: 0, mult: 4.0 },
    { code: 'hd', base: 'h', dots: 1, mult: 3.0 },
    { code: 'h', base: 'h', dots: 0, mult: 2.0 },
    { code: 'qd', base: 'q', dots: 1, mult: 1.5 },
    { code: 'q', base: 'q', dots: 0, mult: 1.0 },
    { code: '8', base: '8', dots: 0, mult: 0.5 },
    { code: '16', base: '16', dots: 0, mult: 0.25 },
  ];
  const out: DottedDuration[] = [];
  let rem = Math.max(0, Math.round(gapTicks));
  const minRest = Math.max(1, Math.round(div * 0.25));
  let guard = 0;
  while (rem >= minRest && guard < 16) {
    guard++;
    let picked: (typeof table)[number] | null = null;
    for (const c of table) {
      const ct = Math.round(c.mult * div);
      if (ct <= rem + Math.max(0, Math.round(div * 0.02))) {
        picked = c;
        break;
      }
    }
    if (!picked) break;
    const ct = Math.max(1, Math.round(picked.mult * div));
    out.push({ code: picked.code, base: picked.base, dots: picked.dots, ticks: ct });
    rem -= ct;
  }
  return out;
}

export function tickToSec(score: ScoreData, tick: number): number {
  const t = Math.max(0, Number(tick) || 0);
  const div = Math.max(1, score.divisions || 4);
  const bpm = score.tempo_bpm > 0 ? score.tempo_bpm : 120;
  const beatDur = 60 / bpm;
  const beats = score.beats_sec;
  const beat = t / div;
  if (!beats || beats.length < 2) return beat * beatDur;
  if (beat <= 0) return Math.max(0, beats[0] + beat * beatDur);
  const last = beats.length - 1;
  if (beat >= last) return Math.max(0, beats[last] + (beat - last) * beatDur);
  const idx = Math.floor(beat);
  return Math.max(0, beats[idx] + (beat - idx) * (beats[idx + 1] - beats[idx]));
}

export function secToTick(score: ScoreData, sec: number): number {
  return Math.round(playbackTick(score, sec));
}

export function playbackTick(score: ScoreData, sec: number): number {
  const s = Math.max(0, Number(sec) || 0);
  const div = Math.max(1, score.divisions || 4);
  const bpm = score.tempo_bpm > 0 ? score.tempo_bpm : 120;
  const beatDur = 60 / bpm;
  const beats = score.beats_sec;
  if (!beats || beats.length < 2) return s * (div / beatDur);
  let beat = 0;
  if (s <= beats[0]) beat = (s - beats[0]) / beatDur;
  else if (s >= beats[beats.length - 1]) {
    beat = beats.length - 1 + (s - beats[beats.length - 1]) / beatDur;
  } else {
    let lo = 0;
    let hi = beats.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (beats[mid] <= s) lo = mid;
      else hi = mid;
    }
    const seg = beats[lo + 1] - beats[lo];
    beat = seg > 1e-9 ? lo + (s - beats[lo]) / seg : lo;
  }
  return Math.max(0, beat * div);
}

export function resolveNoteBends(
  score: ScoreData,
  note: TabNote,
  used?: Set<number>,
): PitchBendPoint[] {
  if (note.pitch_bends && note.pitch_bends.length > 0) {
    return note.pitch_bends;
  }
  if (!score.notes || score.notes.length === 0) return [];
  const tSec = tickToSec(score, note.tick);
  let bestIdx = -1;
  let bestDelta = Infinity;
  for (let i = 0; i < score.notes.length; i++) {
    if (used?.has(i)) continue;
    const ev = score.notes[i];
    if (ev.midi_pitch !== note.midi_pitch) continue;
    if (!ev.pitch_bends || ev.pitch_bends.length === 0) continue;
    const dt = Math.abs(ev.start_sec - tSec);
    if (dt <= BEND_MATCH_MAX_SEC && dt < bestDelta) {
      bestDelta = dt;
      bestIdx = i;
    }
  }
  if (bestIdx < 0) return [];
  used?.add(bestIdx);
  return score.notes[bestIdx].pitch_bends ?? [];
}

export function summarizeBend(bends: PitchBendPoint[]): {
  peakCents: number;
  label: string;
  hasRelease: boolean;
} | null {
  if (!bends.length) return null;
  let peakIdx = 0;
  let peakVal = 0;
  for (let i = 0; i < bends.length; i++) {
    const c = Number(bends[i].cents) || 0;
    if (Math.abs(c) > Math.abs(peakVal)) {
      peakVal = c;
      peakIdx = i;
    }
  }
  const absPeak = Math.abs(peakVal);
  if (absPeak < BEND_THRESHOLD_CENTS) return null;

  let label: string;
  if (absPeak >= 375) label = '2';
  else if (absPeak >= 270) label = '1 1/2';
  else if (absPeak >= 170) label = 'full';
  else if (absPeak >= 125) label = '3/4';
  else if (absPeak >= 75) label = '1/2';
  else label = '1/4';

  const last = Number(bends[bends.length - 1].cents) || 0;
  const hasRelease =
    peakIdx < bends.length - 1 && Math.abs(peakVal - last) >= 30;
  return { peakCents: peakVal, label, hasRelease };
}

export interface RenderedScoreMetrics {
  measureWidth: number;
  startX: number;
  ticksPerMeasure: number;
  totalMeasures: number;
  outOfRangeCount: number;
  measureWidths?: number[];
  measureStarts?: number[];
  tickAnchors?: Array<{ tick: number; x: number }>;
  keySpec?: string;
  capo?: number;
}

// Use the actual engraving positions. Dense measures are wider than silent
// ones, and the first staff reserves additional room for the key signature.
export function scorePosition(metrics: RenderedScoreMetrics, tick: number): number {
  const { ticksPerMeasure, totalMeasures, startX, measureWidth, tickAnchors = [] } = metrics;
  const m = Math.min(totalMeasures - 1, Math.floor(tick / ticksPerMeasure));
  const origin = metrics.measureStarts?.[m] ?? startX + m * measureWidth;
  const end = origin + (metrics.measureWidths?.[m] ?? measureWidth);
  let left = { tick: m * ticksPerMeasure, x: m === 0 ? startX : origin };
  let right = { tick: (m + 1) * ticksPerMeasure, x: end };
  let lo = 0;
  let hi = tickAnchors.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (tickAnchors[mid].tick <= tick) lo = mid + 1;
    else hi = mid;
  }
  if (lo && tickAnchors[lo - 1].tick >= left.tick) left = tickAnchors[lo - 1];
  if (lo < tickAnchors.length && tickAnchors[lo].tick <= right.tick) right = tickAnchors[lo];
  const t = Math.min(1, (tick - left.tick) / (right.tick - left.tick));
  return left.x + (right.x - left.x) * t;
}

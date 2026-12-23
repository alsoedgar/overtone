import type { PitchBendPoint, ScoreData, TabNote } from './types';

const BEND_THRESHOLD_CENTS = 35;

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
  const s = Math.max(0, Number(sec) || 0);
  const div = Math.max(1, score.divisions || 4);
  const bpm = score.tempo_bpm > 0 ? score.tempo_bpm : 120;
  const beatDur = 60 / bpm;
  const beats = score.beats_sec;
  if (!beats || beats.length < 2) return Math.max(0, Math.round(s * (div / beatDur)));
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
  return Math.max(0, Math.round(beat * div));
}

export function resolveNoteBends(score: ScoreData, note: TabNote): PitchBendPoint[] {
  if (note.pitch_bends && note.pitch_bends.length > 0) {
    return note.pitch_bends;
  }
  if (!score.notes || score.notes.length === 0) return [];
  const tSec = tickToSec(score, note.tick);
  let best: PitchBendPoint[] = [];
  let bestDelta = 0.14;
  for (const ev of score.notes) {
    if (ev.midi_pitch !== note.midi_pitch) continue;
    if (!ev.pitch_bends || ev.pitch_bends.length === 0) continue;
    const dt = Math.abs(ev.start_sec - tSec);
    if (dt <= bestDelta) {
      bestDelta = dt;
      best = ev.pitch_bends;
    }
  }
  return best;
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
  else if (absPeak >= 35) label = '1/4';
  else label = `${peakVal >= 0 ? '+' : ''}${Math.round(peakVal)}c`;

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
}

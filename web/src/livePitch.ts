import { midiName } from './api';

export interface FretPosition {
  stringNumber: number;
  fret: number;
  dispFret: number;
  belowCapo: boolean;
}

export interface LivePitchInfo {
  hz: number;
  midi: number;
  name: string;
  cents: number;
  confidence: number;
  rms: number;
  position: FretPosition | null;
}

export interface LiveNoteEvent {
  id: number;
  startSec: number;
  durationSec: number;
  midi: number;
  name: string;
  hz: number;
  cents: number;
  position: FretPosition | null;
  active: boolean;
}

export const INSTRUMENT_OPEN_MIDI: Record<string, readonly number[] | null> = {
  guitar: [64, 59, 55, 50, 45, 40],
  dropd: [64, 59, 55, 50, 45, 38],
  bass: [43, 38, 33, 28],
  ukulele: [69, 64, 60, 67],
  vocals: null,
};

export function mapPitchToPosition(
  midi: number,
  instrument: string,
  capo: number,
  maxFret = 24,
): FretPosition | null {
  const openMidi = INSTRUMENT_OPEN_MIDI[instrument];
  if (!openMidi) return null;
  const safeCapo = Math.max(0, Math.min(12, Math.round(capo)));

  let bestAbove: FretPosition | null = null;
  let bestBelow: FretPosition | null = null;

  for (let i = 0; i < openMidi.length; i++) {
    const fret = midi - openMidi[i];
    if (fret < 0 || fret > maxFret) continue;
    const dispFret = fret - safeCapo;
    const pos: FretPosition = {
      stringNumber: i + 1,
      fret,
      dispFret,
      belowCapo: dispFret < 0,
    };
    if (dispFret >= 0) {
      if (!bestAbove || dispFret < bestAbove.dispFret) {
        bestAbove = pos;
      }
    } else if (!bestBelow || fret < bestBelow.fret) {
      bestBelow = pos;
    }
  }
  return bestAbove ?? bestBelow;
}

export function formatPositionLabel(
  pos: FretPosition | null,
  instrument: string,
  capo: number,
): string {
  if (instrument === 'all' || instrument === 'full') return 'Full mix';
  if (instrument === 'piano') return 'Piano';
  if (instrument === 'vocals') return 'Vocal';
  if (!INSTRUMENT_OPEN_MIDI[instrument]) return 'Unknown';
  if (!pos) return 'Out of range';
  if (capo > 0) {
    if (pos.belowCapo) return `Str ${pos.stringNumber} Fret ${pos.fret} (below capo)`;
    return `Str ${pos.stringNumber} Fret ${pos.dispFret} (neck ${pos.fret})`;
  }
  return `Str ${pos.stringNumber} Fret ${pos.fret}`;
}

export function formatPositionShort(pos: FretPosition | null, instrument: string): string {
  if (instrument === 'all' || instrument === 'full') return 'All';
  if (instrument === 'piano') return 'Piano';
  if (instrument === 'vocals') return 'Vox';
  if (!INSTRUMENT_OPEN_MIDI[instrument]) return '?';
  if (!pos) return '--';
  if (pos.belowCapo) return `S${pos.stringNumber} F${pos.fret}*`;
  return `S${pos.stringNumber} F${pos.dispFret}`;
}

const MIN_HZ = 40;
const MAX_HZ = 1800;
const RMS_FLOOR = 0.007;
const YIN_THRESHOLD = 0.16;
const YIN_FALLBACK_MAX = 0.22;

export class YinPitchDetector {
  private decimBuf = new Float32Array(2048);
  private diffBuf = new Float32Array(1280);
  private cmndBuf = new Float32Array(1280);

  detect(
    timeDomain: Float32Array,
    sampleRate: number,
    refA4: number,
    instrument: string,
    capo: number,
  ): LivePitchInfo | null {
    const n = timeDomain.length;
    if (n < 512 || sampleRate <= 0) return null;

    let sumSq = 0;
    for (let i = 0; i < n; i++) {
      const s = timeDomain[i];
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / n);
    if (rms < RMS_FLOOR) return null;

    // 2x decimation above 32 kHz keeps bass fundamentals down to 40 Hz fast (~0.4 ms/frame).
    let sig: Float32Array;
    let effSr: number;
    let sigLen: number;
    if (sampleRate > 32000) {
      sigLen = n >> 1;
      if (this.decimBuf.length < sigLen) {
        this.decimBuf = new Float32Array(sigLen);
      }
      for (let i = 0; i < sigLen; i++) {
        this.decimBuf[i] = 0.5 * (timeDomain[i * 2] + timeDomain[i * 2 + 1]);
      }
      sig = this.decimBuf;
      effSr = sampleRate * 0.5;
    } else {
      sig = timeDomain;
      sigLen = n;
      effSr = sampleRate;
    }

    const windowSize = Math.min(1024, sigLen >> 1);
    const minTau = Math.max(2, Math.floor(effSr / MAX_HZ));
    const maxTau = Math.min(windowSize - 2, Math.floor(effSr / MIN_HZ));
    if (maxTau <= minTau + 2) return null;

    if (this.diffBuf.length <= maxTau + 1) {
      this.diffBuf = new Float32Array(maxTau + 2);
      this.cmndBuf = new Float32Array(maxTau + 2);
    }
    const diff = this.diffBuf;
    const cmnd = this.cmndBuf;
    diff[0] = 0;
    cmnd[0] = 1;

    // Step 1 & 2: YIN squared difference + cumulative mean normalized difference.
    let runningSum = 0;
    for (let tau = 1; tau <= maxTau; tau++) {
      let sum = 0;
      for (let i = 0; i < windowSize; i++) {
        const d = sig[i] - sig[i + tau];
        sum += d * d;
      }
      diff[tau] = sum;
      runningSum += sum;
      cmnd[tau] = runningSum > 1e-12 ? (sum * tau) / runningSum : 1;
    }

    // Step 3: first local minimum below absolute threshold.
    let bestTau = -1;
    let bestVal = 1;
    for (let tau = minTau; tau <= maxTau; tau++) {
      if (cmnd[tau] < YIN_THRESHOLD) {
        while (tau + 1 <= maxTau && cmnd[tau + 1] < cmnd[tau]) {
          tau++;
        }
        bestTau = tau;
        bestVal = cmnd[tau];
        break;
      }
    }

    if (bestTau < 0) {
      let globalMin = 1;
      let globalTau = -1;
      for (let tau = minTau; tau <= maxTau; tau++) {
        if (cmnd[tau] < globalMin) {
          globalMin = cmnd[tau];
          globalTau = tau;
        }
      }
      if (globalTau < 0 || globalMin >= YIN_FALLBACK_MAX) return null;
      bestTau = globalTau;
      bestVal = globalMin;
    }

    // Step 4: parabolic interpolation around local lag minimum.
    let betterTau = bestTau;
    if (bestTau > 1 && bestTau < maxTau) {
      const s0 = cmnd[bestTau - 1];
      const s1 = cmnd[bestTau];
      const s2 = cmnd[bestTau + 1];
      const denom = 2 * (2 * s1 - s2 - s0);
      if (Math.abs(denom) > 1e-9) {
        betterTau = bestTau + (s2 - s0) / denom;
      }
    }
    if (betterTau <= 0) return null;

    const hz = effSr / betterTau;
    if (!Number.isFinite(hz) || hz < MIN_HZ || hz > MAX_HZ) return null;

    const safeA4 = refA4 > 200 && refA4 < 800 ? refA4 : 440;
    const midiFloat = 69 + 12 * Math.log2(hz / safeA4);
    const midi = Math.round(midiFloat);
    const cents = (midiFloat - midi) * 100;

    return {
      hz,
      midi,
      name: midiName(midi),
      cents,
      confidence: Math.max(0, Math.min(1, 1 - bestVal)),
      rms,
      position: mapPitchToPosition(midi, instrument, capo),
    };
  }
}

export class LiveTranscriptTracker {
  private readonly maxEvents: number;
  private events: LiveNoteEvent[] = [];
  private nextId = 1;
  private originMs = performance.now();
  private activeEvent: LiveNoteEvent | null = null;
  private pendingMidi: number | null = null;
  private pendingCount = 0;
  private silentCount = 0;
  private current: LivePitchInfo | null = null;

  constructor(maxEvents = 40) {
    this.maxEvents = maxEvents;
  }

  reset(nowMs = performance.now()): void {
    this.events = [];
    this.activeEvent = null;
    this.pendingMidi = null;
    this.pendingCount = 0;
    this.silentCount = 0;
    this.current = null;
    this.originMs = nowMs;
  }

  getEvents(): readonly LiveNoteEvent[] {
    return this.events;
  }

  getCurrent(): LivePitchInfo | null {
    return this.current;
  }

  endActiveNote(): boolean {
    if (!this.activeEvent) return false;
    this.activeEvent.active = false;
    this.activeEvent = null;
    this.pendingMidi = null;
    this.pendingCount = 0;
    this.silentCount = 0;
    this.current = null;
    return true;
  }

  push(pitch: LivePitchInfo | null, nowMs = performance.now()): boolean {
    const tSec = Math.max(0, (nowMs - this.originMs) / 1000);
    this.current = pitch;
    let changed = false;

    if (!pitch) {
      this.pendingMidi = null;
      this.pendingCount = 0;
      this.silentCount += 1;
      if (this.activeEvent && this.silentCount >= 3) {
        this.activeEvent.active = false;
        this.activeEvent = null;
        changed = true;
      }
      return changed;
    }

    this.silentCount = 0;

    if (this.activeEvent && this.activeEvent.midi === pitch.midi) {
      this.activeEvent.durationSec = Math.max(0.05, tSec - this.activeEvent.startSec);
      this.activeEvent.hz = this.activeEvent.hz * 0.65 + pitch.hz * 0.35;
      this.activeEvent.cents = this.activeEvent.cents * 0.65 + pitch.cents * 0.35;
      this.activeEvent.position = pitch.position;
      this.pendingMidi = null;
      this.pendingCount = 0;
      return true;
    }

    if (this.pendingMidi === pitch.midi) {
      this.pendingCount += 1;
    } else {
      this.pendingMidi = pitch.midi;
      this.pendingCount = 1;
    }

    // Require 2 consecutive agreeing frames (~100 ms at 20 Hz) to ignore transient glitches.
    if (this.pendingCount >= 2) {
      if (this.activeEvent) {
        this.activeEvent.active = false;
      }
      const ev: LiveNoteEvent = {
        id: this.nextId++,
        startSec: Math.max(0, tSec - 0.05),
        durationSec: 0.05,
        midi: pitch.midi,
        name: pitch.name,
        hz: pitch.hz,
        cents: pitch.cents,
        position: pitch.position,
        active: true,
      };
      this.events.push(ev);
      if (this.events.length > this.maxEvents) {
        this.events.splice(0, this.events.length - this.maxEvents);
      }
      this.activeEvent = ev;
      this.pendingMidi = null;
      this.pendingCount = 0;
      changed = true;
    }

    return changed;
  }

  recomputePositions(instrument: string, capo: number): void {
    for (const ev of this.events) {
      ev.position = mapPitchToPosition(ev.midi, instrument, capo);
    }
    if (this.current) {
      this.current.position = mapPitchToPosition(this.current.midi, instrument, capo);
    }
  }
}

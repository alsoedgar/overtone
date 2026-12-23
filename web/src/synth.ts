import { clamp, midiToHz } from './api';
import { resolveNoteBends, tickToSec } from './scoreTiming';
import type { PitchBendPoint, ScoreData, ScoreNoteEvent } from './types';

export type PlaybackSourceMode = 'original' | 'simulated' | 'blend';

export interface SynthPlaybackOptions {
  score: ScoreData;
  instrument: string;
  instrumentFilter?: string;
  refA4: number;
  startSec: number;
  speed: number;
  volume: number;
  loopA: number | null;
  loopB: number | null;
  loopOn: boolean;
  onTick?: (sec: number) => void;
  onEnd?: () => void;
}

interface ScheduledNoteItem {
  midi_pitch: number;
  velocity: number;
  t0: number;
  t1: number;
  bends: PitchBendPoint[];
  voice: string;
}

export function normalizeSynthInstrument(raw?: string): string {
  const s = (raw ?? '').trim().toLowerCase();
  if (!s) return '';
  if (s === 'vocals' || s === 'vocal' || s === 'voice' || s === 'singing' || s === 'melody') {
    return 'vocals';
  }
  if (s === 'dropd' || s === 'drop_d' || s === 'drop-d' || s === 'drop d') return 'dropd';
  if (s.includes('guitar') || s === 'gtr' || s === 'acoustic' || s === 'electric') return 'guitar';
  if (s.includes('piano') || s === 'keys' || s === 'keyboard' || s === 'synth' || s === 'organ') {
    return 'piano';
  }
  if (s.includes('bass')) return 'bass';
  if (s.includes('ukulele') || s === 'uke') return 'ukulele';
  if (s === 'all' || s === 'full') return 'all';
  return 'other';
}

export function filterScoreNotes(notes: ScoreNoteEvent[], filter: string): ScoreNoteEvent[] {
  const norm = normalizeSynthInstrument(filter);
  if (!norm || norm === 'all') return notes;
  return notes.filter((n) => {
    const inst = normalizeSynthInstrument(n.instrument);
    if (norm === 'guitar' || norm === 'dropd') {
      return inst === 'guitar' || inst === 'dropd';
    }
    return inst === norm;
  });
}

const kLookaheadSec = 0.25;

// Builds a mono Karplus-Strong plucked string buffer with damping.
function buildPluckBuffer(
  ctx: AudioContext,
  freqHz: number,
  durSec: number,
  brightness: number,
): AudioBuffer {
  const sr = ctx.sampleRate;
  const total = Math.max(256, Math.floor(sr * Math.min(durSec + 0.25, 4.5)));
  const buf = ctx.createBuffer(1, total, sr);
  const out = buf.getChannelData(0);
  const period = Math.max(2, Math.round(sr / Math.max(40, freqHz)));
  const delay = new Float32Array(period);
  // Seed with deterministic filtered noise burst so repeated previews match.
  let seed = (Math.round(freqHz * 100) ^ 0x9e3779b9) >>> 0;
  let lp = 0;
  for (let i = 0; i < period; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const white = (seed / 0xffffffff) * 2 - 1;
    lp = lp * (1 - brightness) + white * brightness;
    delay[i] = lp;
  }
  const damp = clamp(0.992 - brightness * 0.002 + Math.min(0.005, freqHz / 200000), 0.97, 0.997);
  let idx = 0;
  for (let i = 0; i < total; i++) {
    const cur = delay[idx];
    const next = delay[(idx + 1) % period];
    out[i] = cur;
    delay[idx] = 0.5 * (cur + next) * damp;
    idx = (idx + 1) % period;
  }
  return buf;
}

function schedulePitchBends(
  param: AudioParam,
  bends: PitchBendPoint[],
  noteStartSec: number,
  audioStart: number,
  speed: number,
): void {
  if (!bends.length) return;
  const rate = Math.max(0.25, speed);
  param.setValueAtTime(0, audioStart);
  let lastRel = 0;
  for (const pt of bends) {
    const t = typeof pt.time_sec === 'number' ? pt.time_sec : noteStartSec;
    const rel = Math.max(0, (t - noteStartSec) / rate);
    const cents = clamp(Number(pt.cents) || 0, -1200, 1200);
    if (rel <= 0.0001 || rel <= lastRel + 0.0001) {
      param.setValueAtTime(cents, audioStart + Math.max(lastRel, rel));
    } else {
      param.linearRampToValueAtTime(cents, audioStart + rel);
    }
    lastRel = Math.max(lastRel, rel);
  }
}

export class ScoreSynthEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private rafId = 0;
  private active = false;
  private opts: SynthPlaybackOptions | null = null;
  private startedAtCtx = 0;
  private startedAtTrack = 0;
  private scheduledUpTo = -1;
  private sortedNotes: ScheduledNoteItem[] = [];

  get isPlaying(): boolean {
    return this.active;
  }

  private ensureContext(): AudioContext {
    if (!this.ctx || this.ctx.state === 'closed') {
      this.ctx = new AudioContext();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.85;
      this.masterGain.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  setVolume(vol: number): void {
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(clamp(vol, 0, 1.2), this.ctx.currentTime, 0.02);
    }
  }

  stop(): void {
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.rafId = 0;
    this.active = false;
    this.opts = null;
    if (this.ctx && this.ctx.state !== 'closed') {
      const old = this.ctx;
      this.ctx = null;
      this.masterGain = null;
      void old.close();
    }
  }

  start(opts: SynthPlaybackOptions): void {
    this.stop();
    const filterNorm = normalizeSynthInstrument(opts.instrumentFilter);
    const useScoreNotes =
      Boolean(opts.instrumentFilter) && Array.isArray(opts.score.notes) && opts.score.notes.length > 0;

    if (!useScoreNotes && !opts.score.tab_notes.length) {
      if (!opts.score.notes?.length) {
        opts.onEnd?.();
        return;
      }
    }

    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') void ctx.resume();
    this.setVolume(opts.volume);
    this.opts = opts;
    this.active = true;

    if ((useScoreNotes || !opts.score.tab_notes.length) && opts.score.notes?.length) {
      const chosen =
        filterNorm && filterNorm !== 'all'
          ? filterScoreNotes(opts.score.notes, filterNorm)
          : opts.score.notes;
      if (!chosen.length) {
        this.sortedNotes = [];
        this.stop();
        opts.onEnd?.();
        return;
      }
      this.sortedNotes = chosen
        .map((n) => {
          const t0 = Math.max(0, Number(n.start_sec) || 0);
          const rawEnd = Number(n.end_sec);
          const t1 = Math.max(t0 + 0.08, Number.isFinite(rawEnd) ? rawEnd : t0 + 0.25);
          const velRaw = Number(n.velocity);
          const vel =
            Number.isFinite(velRaw) && velRaw > 1
              ? clamp(velRaw / 127, 0.15, 1.0)
              : clamp(Number.isFinite(velRaw) ? velRaw : 0.75, 0.15, 1.0);
          const tagInst = normalizeSynthInstrument(n.instrument);
          const voice =
            filterNorm && filterNorm !== 'all'
              ? filterNorm
              : tagInst && tagInst !== 'other' && tagInst !== 'all'
                ? tagInst
                : opts.instrument;
          return {
            midi_pitch: n.midi_pitch,
            velocity: vel,
            t0,
            t1,
            bends: Array.isArray(n.pitch_bends) ? n.pitch_bends : [],
            voice,
          };
        })
        .sort((a, b) => a.t0 - b.t0);
    } else {
      const voice = filterNorm && filterNorm !== 'all' ? filterNorm : opts.instrument;
      this.sortedNotes = opts.score.tab_notes
        .map((note) => {
          const t0 = tickToSec(opts.score, note.tick);
          const t1 = Math.max(t0 + 0.1, tickToSec(opts.score, note.tick + note.duration_ticks));
          return {
            midi_pitch: note.midi_pitch,
            velocity: note.velocity,
            t0,
            t1,
            bends: resolveNoteBends(opts.score, note),
            voice,
          };
        })
        .sort((a, b) => a.t0 - b.t0);
    }

    this.startedAtCtx = ctx.currentTime + 0.03;
    this.startedAtTrack = Math.max(0, opts.startSec);
    this.scheduledUpTo = this.startedAtTrack - 0.001;

    const totalEnd = Math.max(
      opts.score.duration_sec || 0,
      this.sortedNotes.reduce((acc, n) => Math.max(acc, n.t1), 0),
    );

    const step = () => {
      if (!this.active || !this.ctx || !this.opts) return;
      const curOpts = this.opts;
      const rate = Math.max(0.25, curOpts.speed);
      const elapsed = Math.max(0, this.ctx.currentTime - this.startedAtCtx);
      let trackNow = this.startedAtTrack + elapsed * rate;

      if (
        curOpts.loopOn &&
        curOpts.loopA !== null &&
        curOpts.loopB !== null &&
        curOpts.loopB > curOpts.loopA &&
        trackNow >= curOpts.loopB
      ) {
        this.startedAtCtx = this.ctx.currentTime + 0.02;
        this.startedAtTrack = curOpts.loopA;
        this.scheduledUpTo = curOpts.loopA - 0.001;
        trackNow = curOpts.loopA;
      }

      const horizon = trackNow + kLookaheadSec * rate;
      for (const item of this.sortedNotes) {
        if (item.t0 <= this.scheduledUpTo) continue;
        if (item.t0 > horizon) break;
        if (item.t0 < this.startedAtTrack - 0.02) continue;
        const when = this.startedAtCtx + Math.max(0, (item.t0 - this.startedAtTrack) / rate);
        const dur = Math.max(0.08, (item.t1 - item.t0) / rate);
        this.scheduleNote(
          this.ctx,
          item.midi_pitch,
          item.velocity,
          when,
          dur,
          item.voice,
          curOpts.refA4,
          item.bends,
          item.t0,
          rate,
        );
      }
      this.scheduledUpTo = horizon;
      curOpts.onTick?.(trackNow);

      if (
        !(curOpts.loopOn && curOpts.loopA !== null && curOpts.loopB !== null) &&
        trackNow >= totalEnd + 0.25
      ) {
        const doneCb = curOpts.onEnd;
        this.stop();
        doneCb?.();
        return;
      }
      this.rafId = requestAnimationFrame(step);
    };
    this.rafId = requestAnimationFrame(step);
  }

  private scheduleNote(
    ctx: AudioContext,
    midi: number,
    velocity: number,
    when: number,
    dur: number,
    instrument: string,
    refA4: number,
    bends: PitchBendPoint[],
    noteStartSec: number,
    speed: number,
  ): void {
    const dest = this.masterGain;
    if (!dest) return;
    const freq = midiToHz(midi, refA4);
    const vel = clamp(velocity || 0.7, 0.15, 1.0);
    const kind =
      instrument === 'full' || instrument === 'all'
        ? midi < 48
          ? 'bass'
          : midi > 67
            ? 'piano'
            : 'guitar'
        : instrument;

    if (kind === 'guitar' || kind === 'dropd' || kind === 'ukulele') {
      const bright = kind === 'ukulele' ? 0.65 : 0.42;
      const src = ctx.createBufferSource();
      src.buffer = buildPluckBuffer(ctx, freq, dur, bright);
      schedulePitchBends(src.detune, bends, noteStartSec, when, speed);
      const body = ctx.createBiquadFilter();
      body.type = 'lowpass';
      body.frequency.setValueAtTime(kind === 'ukulele' ? 4200 : 2800, when);
      body.frequency.exponentialRampToValueAtTime(950, when + dur);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, when);
      g.gain.linearRampToValueAtTime(vel * 0.42, when + 0.006);
      g.gain.exponentialRampToValueAtTime(0.0001, when + dur + 0.18);
      src.connect(body);
      body.connect(g);
      g.connect(dest);
      src.start(when);
      src.stop(when + dur + 0.22);
      return;
    }

    if (kind === 'bass') {
      const osc = ctx.createOscillator();
      const sub = ctx.createOscillator();
      osc.type = 'sawtooth';
      sub.type = 'triangle';
      osc.frequency.setValueAtTime(freq, when);
      sub.frequency.setValueAtTime(freq * 0.5, when);
      schedulePitchBends(osc.detune, bends, noteStartSec, when, speed);
      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.setValueAtTime(900, when);
      lp.frequency.exponentialRampToValueAtTime(220, when + dur);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, when);
      g.gain.linearRampToValueAtTime(vel * 0.34, when + 0.01);
      g.gain.exponentialRampToValueAtTime(0.0001, when + dur + 0.08);
      osc.connect(lp);
      sub.connect(lp);
      lp.connect(g);
      g.connect(dest);
      osc.start(when);
      sub.start(when);
      osc.stop(when + dur + 0.1);
      sub.stop(when + dur + 0.1);
      return;
    }

    if (kind === 'vocals') {
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, when);
      schedulePitchBends(osc.detune, bends, noteStartSec, when, speed);
      const vib = ctx.createOscillator();
      const vibGain = ctx.createGain();
      vib.frequency.value = 5.4;
      vibGain.gain.value = dur > 0.28 ? 14 : 0;
      vib.connect(vibGain);
      vibGain.connect(osc.detune);
      const f1 = ctx.createBiquadFilter();
      f1.type = 'bandpass';
      f1.frequency.value = 720;
      f1.Q.value = 3.2;
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, when);
      g.gain.linearRampToValueAtTime(vel * 0.28, when + 0.035);
      g.gain.setValueAtTime(vel * 0.22, when + Math.max(0.04, dur - 0.06));
      g.gain.exponentialRampToValueAtTime(0.0001, when + dur + 0.08);
      osc.connect(f1);
      f1.connect(g);
      g.connect(dest);
      osc.start(when);
      vib.start(when);
      osc.stop(when + dur + 0.1);
      vib.stop(when + dur + 0.1);
      return;
    }

    // Piano: layered additive harmonics with fast upper-partial decay.
    const partials: Array<[number, number, number]> = [
      [1, 0.24, 1.0],
      [2, 0.11, 0.65],
      [3, 0.045, 0.42],
      [4, 0.02, 0.28],
    ];
    for (const [mult, amp, decayScale] of partials) {
      const osc = ctx.createOscillator();
      osc.type = mult === 1 ? 'triangle' : 'sine';
      osc.frequency.setValueAtTime(freq * mult, when);
      schedulePitchBends(osc.detune, bends, noteStartSec, when, speed);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, when);
      g.gain.linearRampToValueAtTime(vel * amp, when + 0.007);
      g.gain.exponentialRampToValueAtTime(0.0001, when + dur * decayScale + 0.12);
      osc.connect(g);
      g.connect(dest);
      osc.start(when);
      osc.stop(when + dur * decayScale + 0.15);
    }
  }
}

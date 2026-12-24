import { clamp, midiToHz } from './api';
import { resolveNoteBends, tickToSec } from './scoreTiming';
import type { PitchBendPoint, ScoreData, ScoreNoteEvent } from './types';

export type PlaybackSourceMode = 'original' | 'simulated' | 'blend';

export interface SynthPlaybackOptions {
  score: ScoreData;
  instrument: string;
  instrumentFilter?: string;
  useTabs?: boolean;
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

function normalizedVelocity(raw?: number): number {
  if (raw === undefined || !Number.isFinite(raw)) return .7;
  return clamp(raw > 1 ? raw / 127 : raw, .025, 1);
}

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
  // Averaging the current and following sample advances the loop by half
  // a sample. Compensate for this when choosing the string length.
  const period = Math.max(2, Math.round(sr / Math.max(40, freqHz) + .5));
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
  private pianoTone = 'grand';
  private articulation = 'auto';
  private baseVolume = 0.85;
  private masterVolume = 0.8;

  setExpression(pianoTone: string, articulation: string): void {
    this.pianoTone = pianoTone;
    this.articulation = articulation;
  }

  get isPlaying(): boolean {
    return this.active;
  }

  private ensureContext(): AudioContext {
    if (!this.ctx || this.ctx.state === 'closed') {
      this.ctx = new AudioContext();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.baseVolume * this.masterVolume;
      // Preserve soft notes while taming the peaks of dense chords.
      const compressor = this.ctx.createDynamicsCompressor();
      compressor.threshold.value = -12;
      compressor.knee.value = 8;
      compressor.ratio.value = 5;
      compressor.attack.value = .004;
      compressor.release.value = .14;
      this.masterGain.connect(compressor).connect(this.ctx.destination);
    }
    return this.ctx;
  }

  private applyGain(): void {
    if (this.masterGain && this.ctx) {
      const target = this.baseVolume * this.masterVolume;
      const param = this.masterGain.gain;
      const now = this.ctx.currentTime;
      param.cancelScheduledValues(now);
      param.setValueAtTime(param.value, now);
      param.linearRampToValueAtTime(target, now + 0.01);
    }
  }

  setMasterVolume(vol: number): void {
    this.masterVolume = clamp(Number.isFinite(vol) ? vol : 0, 0, 1);
    this.applyGain();
  }

  setVolume(vol: number): void {
    this.baseVolume = clamp(vol, 0, 1.2);
    this.applyGain();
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
      !opts.useTabs && Array.isArray(opts.score.notes) && opts.score.notes.length > 0;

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
          const t1 = Math.max(t0 + 0.025, Number.isFinite(rawEnd) ? rawEnd : t0 + 0.25);
          const tagInst = normalizeSynthInstrument(n.instrument);
          const voice =
            filterNorm && filterNorm !== 'all'
              ? filterNorm
              : tagInst && tagInst !== 'other' && tagInst !== 'all'
                ? tagInst
                : opts.instrument;
          return {
            midi_pitch: n.midi_pitch,
            velocity: normalizedVelocity(n.velocity),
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
          const t1 = Math.max(t0 + 0.025, tickToSec(opts.score, note.tick + note.duration_ticks));
          return {
            midi_pitch: note.midi_pitch,
            velocity: normalizedVelocity(note.velocity),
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

      const loopEnd = curOpts.loopOn && curOpts.loopB !== null && curOpts.loopA !== null &&
        curOpts.loopB > curOpts.loopA ? curOpts.loopB : Infinity;
      const horizon = Math.min(loopEnd, trackNow + kLookaheadSec * rate);
      for (const item of this.sortedNotes) {
        if (item.t0 <= this.scheduledUpTo) continue;
        if (item.t0 > horizon || item.t0 >= loopEnd) break;
        if (item.t0 < this.startedAtTrack - 0.02) continue;
        const when = this.startedAtCtx + Math.max(0, (item.t0 - this.startedAtTrack) / rate);
        const dur = Math.max(0.025, (Math.min(item.t1, loopEnd) - item.t0) / rate);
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
    const vel = velocity;
    // Use performed note lengths for the default gate. A short key press
    // damps quickly; a held key can ring after the initial strike.
    const short = this.articulation === 'staccato';
    const held = this.articulation === 'sustained';
    const gate = short ? Math.max(.025, Math.min(.17, dur * .52)) : dur;
    const release = short ? .032 : held ? .68 : clamp(dur * .35, .045, .24);
    const kind =
      instrument === 'full' || instrument === 'all'
        ? midi < 48
          ? 'bass'
          : midi > 67
            ? 'piano'
            : 'guitar'
        : instrument;

    if (kind === 'guitar' || kind === 'dropd' || kind === 'ukulele') {
      const bright = (kind === 'ukulele' ? .44 : .23) + vel * .38;
      const src = ctx.createBufferSource();
      src.buffer = buildPluckBuffer(ctx, freq, gate + release, bright);
      const period = Math.round(ctx.sampleRate / Math.max(40, freq) + .5);
      src.playbackRate.value = (period - .5) * freq / ctx.sampleRate;
      schedulePitchBends(src.detune, bends, noteStartSec, when, speed);
      const body = ctx.createBiquadFilter();
      body.type = 'lowpass';
      body.frequency.setValueAtTime(1400 + bright * 5100, when);
      body.frequency.exponentialRampToValueAtTime(Math.max(1100, freq), when + gate);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, when);
      g.gain.linearRampToValueAtTime(vel * 0.42, when + 0.006);
      g.gain.exponentialRampToValueAtTime(vel * .19, when + gate);
      g.gain.exponentialRampToValueAtTime(.0001, when + gate + release);
      src.connect(body);
      body.connect(g);
      g.connect(dest);
      src.start(when);
      src.stop(when + gate + release);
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
      schedulePitchBends(sub.detune, bends, noteStartSec, when, speed);
      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.setValueAtTime(380 + vel * 960, when);
      lp.frequency.exponentialRampToValueAtTime(Math.max(freq * 1.5, 220), when + gate);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, when);
      g.gain.linearRampToValueAtTime(vel * .24, when + .008);
      g.gain.exponentialRampToValueAtTime(vel * .11, when + gate);
      g.gain.exponentialRampToValueAtTime(.0001, when + gate + release);
      osc.connect(lp);
      sub.connect(lp);
      lp.connect(g);
      g.connect(dest);
      osc.start(when);
      sub.start(when);
      osc.stop(when + gate + release);
      sub.stop(when + gate + release);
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
      vibGain.gain.setValueAtTime(0, when + .15);
      if (!bends.length && gate > .28) vibGain.gain.linearRampToValueAtTime(11, when + .28);
      vib.connect(vibGain);
      vibGain.connect(osc.detune);
      const f1 = ctx.createBiquadFilter();
      f1.type = 'bandpass';
      f1.frequency.value = 720;
      f1.Q.value = 3.2;
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, when);
      g.gain.linearRampToValueAtTime(vel * .28, when + Math.min(.035, gate * .5));
      g.gain.setValueAtTime(vel * .22, when + gate);
      g.gain.exponentialRampToValueAtTime(.0001, when + gate + release);
      osc.connect(f1);
      f1.connect(g);
      g.connect(dest);
      osc.start(when);
      vib.start(when);
      osc.stop(when + gate + release);
      vib.stop(when + gate + release);
      return;
    }

    // Piano model: a harder strike excites brighter partials. Their natural
    // decay is independent of key release. The electric preset adds a tine.
    const felt = this.pianoTone === 'felt';
    const electric = this.pianoTone === 'electric';
    const partials = electric ? [1, .17, .08, .035, .02, .22] :
      felt ? [1, .31, .085, .025] : [1, .52, .29, .14, .075, .045];
    const ring = clamp(1.8 * Math.pow(220 / freq, .48), .26, 3.8);
    const attack = felt ? .017 : .009 - .006 * vel;
    for (const [index, amplitude] of partials.entries()) {
      const harmonic = index + 1;
      const ratio = electric && harmonic === 6 ? 6.78 :
        harmonic * Math.sqrt(1 + .00014 * (harmonic ** 2 - 1));
      if (freq * ratio >= ctx.sampleRate * .48) break;
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq * ratio, when);
      schedulePitchBends(osc.detune, bends, noteStartSec, when, speed);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, when);
      const peak = .22 * amplitude * vel * (index ? .16 + vel ** 1.5 : 1);
      const decay = ring / (1 + .46 * index ** 1.6);
      g.gain.linearRampToValueAtTime(peak, when + attack);
      const tail = Math.max(.0001, peak * Math.exp(-(gate - attack) / decay));
      g.gain.exponentialRampToValueAtTime(tail, when + gate);
      g.gain.exponentialRampToValueAtTime(.0001, when + gate + release);
      osc.connect(g);
      g.connect(dest);
      osc.start(when);
      osc.stop(when + gate + release);
    }
  }
}

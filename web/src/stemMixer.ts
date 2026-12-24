import { HEADER_BYTES } from './pcm';

// Keep two short windows per audible part instead of decoding six complete
// songs into float buffers. The server already supports PCM byte ranges.
const WINDOW_SEC = 8;
const LEAD_SEC = 0.015;
const FADE_IN_SEC = 0.01;
const DRIFT_SOFT_SEC = 0.04;
const DRIFT_HARD_SEC = 0.09;
// Guess enough bytes to pull the 44-byte header and the entire first 8s window
// (up to 48 kHz stereo PCM16) in a single HTTP round-trip.
const INITIAL_RANGE_BYTES = HEADER_BYTES + 48000 * 2 * 2 * WINDOW_SEC;
const IS_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

interface StemFormat {
  rate: number;
  channels: number;
  frames: number;
}

interface Stem {
  name: string;
  gain: GainNode;
  volume: number;
  format?: StemFormat;
}

interface Clip {
  buffer: AudioBuffer;
  source?: AudioBufferSourceNode;
  fade?: GainNode;
}

export function decodePcm16(
  bytes: ArrayBuffer, byteOffset: number, channels: number, count: number,
  buffer: AudioBuffer, forceDataView = false,
): void {
  const out = Array.from({ length: channels }, (_, ch) => buffer.getChannelData(ch));
  const scale = 1 / 32768;
  if (!forceDataView && IS_LITTLE_ENDIAN && (byteOffset & 1) === 0 &&
      bytes.byteLength - byteOffset >= count * channels * 2) {
    const pcm = new Int16Array(bytes, byteOffset, count * channels);
    if (channels === 1) {
      const ch0 = out[0];
      for (let frame = 0; frame < count; ++frame) ch0[frame] = pcm[frame] * scale;
    } else if (channels === 2) {
      const ch0 = out[0];
      const ch1 = out[1];
      for (let frame = 0, i = 0; frame < count; ++frame, i += 2) {
        ch0[frame] = pcm[i] * scale;
        ch1[frame] = pcm[i + 1] * scale;
      }
    } else {
      for (let frame = 0, i = 0; frame < count; ++frame) {
        for (let ch = 0; ch < channels; ++ch, ++i) {
          out[ch][frame] = pcm[i] * scale;
        }
      }
    }
    return;
  }
  const data = new DataView(bytes, byteOffset, count * channels * 2);
  for (let frame = 0, off = 0; frame < count; ++frame) {
    for (let ch = 0; ch < channels; ++ch, off += 2) {
      out[ch][frame] = data.getInt16(off, true) * scale;
    }
  }
}

function parseWavHeader(bytes: ArrayBuffer): StemFormat {
  if (bytes.byteLength < HEADER_BYTES) throw new Error('Incomplete stem header');
  const header = new DataView(bytes, 0, HEADER_BYTES);
  const channels = header.getUint16(22, true);
  const rate = header.getUint32(24, true);
  const frames = header.getUint32(40, true) / (2 * channels);
  if (header.getUint32(0) !== 0x52494646 || header.getUint32(36) !== 0x64617461 ||
      header.getUint16(20, true) !== 1 || header.getUint16(34, true) !== 16 ||
      !channels || channels > 32 || !Number.isInteger(frames) || rate < 8000 || rate > 192000) {
    throw new Error('Unsupported stem format');
  }
  return { channels, rate, frames };
}

async function readRange(name: string, revision: number, start: number, end: number,
                         signal: AbortSignal): Promise<ArrayBuffer> {
  const res = await fetch('/api/audio?stem=' + encodeURIComponent(name) + '&g=' + revision, {
    signal, cache: 'no-store', headers: { Range: 'bytes=' + start + '-' + end },
  });
  if (res.status !== 206 || res.headers.get('etag') !== '"' + revision + '-' + name + '"' ||
      !res.headers.get('content-range')?.startsWith('bytes ' + start + '-' + end + '/')) {
    await res.body?.cancel();
    throw new Error('Unexpected stem range');
  }
  const bytes = await res.arrayBuffer();
  if (bytes.byteLength !== end - start + 1) throw new Error('Incomplete stem');
  return bytes;
}

async function readInitialRange(name: string, revision: number, requestedEnd: number,
                                signal: AbortSignal): Promise<ArrayBuffer> {
  const res = await fetch('/api/audio?stem=' + encodeURIComponent(name) + '&g=' + revision, {
    signal, cache: 'no-store', headers: { Range: 'bytes=0-' + requestedEnd },
  });
  const contentRange = res.headers.get('content-range') || '';
  const match = /^bytes 0-(\d+)\/(\d+)$/.exec(contentRange);
  if (res.status !== 206 || res.headers.get('etag') !== '"' + revision + '-' + name + '"' ||
      !match) {
    await res.body?.cancel();
    throw new Error('Unexpected stem range');
  }
  const actualEnd = Number(match[1]);
  const total = Number(match[2]);
  if (!Number.isInteger(actualEnd) || !Number.isInteger(total) ||
      actualEnd !== Math.min(requestedEnd, total - 1)) {
    await res.body?.cancel();
    throw new Error('Unexpected stem range');
  }
  const bytes = await res.arrayBuffer();
  if (bytes.byteLength !== actualEnd + 1 || bytes.byteLength < HEADER_BYTES) {
    throw new Error('Incomplete stem');
  }
  return bytes;
}

async function readClip(ctx: AudioContext, stem: Stem, revision: number, start: number,
                        signal: AbortSignal): Promise<AudioBuffer> {
  if (!stem.format && start === 0) {
    // Parse header and first window PCM in one HTTP round-trip.
    const initial = await readInitialRange(stem.name, revision, INITIAL_RANGE_BYTES - 1, signal);
    stem.format = parseWavHeader(initial);
    const { channels, rate, frames } = stem.format;
    const count = Math.min(frames, WINDOW_SEC * rate);
    if (count <= 0) throw new Error('Stem shorter than the recording');
    const needBytes = count * channels * 2;
    const haveBytes = initial.byteLength - HEADER_BYTES;
    const buffer = ctx.createBuffer(channels, count, rate);
    if (haveBytes >= needBytes) {
      decodePcm16(initial, HEADER_BYTES, channels, count, buffer);
      return buffer;
    }
    const tail = await readRange(
      stem.name, revision, HEADER_BYTES + haveBytes, HEADER_BYTES + needBytes - 1, signal);
    const joined = new Uint8Array(needBytes);
    joined.set(new Uint8Array(initial, HEADER_BYTES, haveBytes), 0);
    joined.set(new Uint8Array(tail), haveBytes);
    decodePcm16(joined.buffer, 0, channels, count, buffer);
    return buffer;
  }
  if (!stem.format) {
    const initial = await readInitialRange(stem.name, revision, HEADER_BYTES - 1, signal);
    stem.format = parseWavHeader(initial);
  }
  const { channels, rate, frames } = stem.format;
  const first = start * rate;
  const count = Math.min(frames - first, WINDOW_SEC * rate);
  if (count <= 0) throw new Error('Stem shorter than the recording');
  const offset = HEADER_BYTES + first * channels * 2;
  const data = await readRange(stem.name, revision, offset,
    offset + count * channels * 2 - 1, signal);
  const buffer = ctx.createBuffer(channels, count, rate);
  decodePcm16(data, 0, channels, count, buffer);
  return buffer;
}

export class StemMixer {
  private static active = new Set<StemMixer>();
  private static globalMasterVolume = 1;

  static setGlobalMasterVolume(volume: number): void {
    const clamped = Number.isFinite(volume) ? Math.max(0, Math.min(1, volume)) : 0;
    StemMixer.globalMasterVolume = clamped;
    for (const mixer of StemMixer.active) mixer.setMasterVolume(clamped);
  }

  private stems = new Map<string, Stem>();
  private windows = new Map<number, Map<Stem, Clip>>();
  private pending?: AbortController;
  private clock?: { time: number; offset: number; rate: number };
  private driftStrikes = 0;
  private masterGain: GainNode;
  private masterVolume: number;
  private limiter?: DynamicsCompressorNode;
  private output: AudioNode;

  constructor(
    private ctx: AudioContext,
    private audio: HTMLAudioElement,
    private revision: number,
    private onLoading: (loading: boolean) => void,
    private onError: () => void,
  ) {
    this.masterVolume = StemMixer.globalMasterVolume;
    this.masterGain = ctx.createGain();
    this.masterGain.gain.value = this.masterVolume;
    if (typeof ctx.createDynamicsCompressor === 'function') {
      // Transparent safety ceiling so summing/boosting stems never harshly clips.
      const limiter = ctx.createDynamicsCompressor();
      limiter.threshold.value = -0.5;
      limiter.knee.value = 0;
      limiter.ratio.value = 20;
      limiter.attack.value = 0.002;
      limiter.release.value = 0.05;
      this.masterGain.connect(limiter);
      limiter.connect(ctx.destination);
      this.limiter = limiter;
    } else {
      this.masterGain.connect(ctx.destination);
    }
    this.output = this.masterGain;
    StemMixer.active.add(this);
  }

  setMasterVolume(volume: number): void {
    const clamped = Number.isFinite(volume) ? Math.max(0, Math.min(1, volume)) : 0;
    if (clamped === this.masterVolume) return;
    this.masterVolume = clamped;
    // Smooth 10 ms ramp prevents clicks and reaches exact digital silence at 0.
    const param = this.masterGain.gain;
    const now = this.ctx.currentTime;
    const value = param.value;
    param.cancelScheduledValues(now);
    param.setValueAtTime(value, now);
    param.linearRampToValueAtTime(clamped, now + 0.01);
  }

  setVolume(name: string, volume: number): void {
    let stem = this.stems.get(name);
    if (!stem) {
      const gain = this.ctx.createGain();
      gain.gain.value = volume;
      gain.connect(this.output);
      stem = { name, volume, gain };
      this.stems.set(name, stem);
    }
    if (volume === stem.volume) return;
    stem.volume = volume;
    // A short ramp avoids slider clicks and reaches true digital silence.
    const param = stem.gain.gain;
    const now = this.ctx.currentTime;
    const value = param.value;
    param.cancelScheduledValues(now);
    param.setValueAtTime(value, now);
    param.linearRampToValueAtTime(volume, now + 0.01);
  }

  private schedule(start: number, clips: Map<Stem, Clip>): void {
    if (!this.clock) return;
    const { time, offset, rate } = this.clock;
    // Compute once per batch. If a fetch was late, skip exactly the same
    // samples on every part and preserve the clock for future windows.
    const due = time + (start - offset) / rate;
    const when = Math.max(due, this.ctx.currentTime + LEAD_SEC);
    const skip = (when - due) * rate;
    for (const [stem, clip] of clips) {
      if (clip.source || !stem.volume || skip >= clip.buffer.duration) continue;
      const source = this.ctx.createBufferSource();
      source.buffer = clip.buffer;
      source.playbackRate.value = rate;
      if (skip > 0) {
        // Tiny per-source fade-in eliminates clicks on mid-song unmute or seek.
        const fade = this.ctx.createGain();
        fade.gain.setValueAtTime(0, when);
        fade.gain.linearRampToValueAtTime(1, when + FADE_IN_SEC);
        source.connect(fade);
        fade.connect(stem.gain);
        clip.fade = fade;
      } else {
        source.connect(stem.gain);
      }
      source.start(when, skip);
      clip.source = source;
    }
  }

  private unschedule(clips: Map<Stem, Clip>): void {
    for (const clip of clips.values()) {
      clip.source?.stop();
      clip.source?.disconnect();
      clip.source = undefined;
      clip.fade?.disconnect();
      clip.fade = undefined;
    }
  }

  stop(): void {
    this.pending?.abort();
    this.pending = undefined;
    this.clock = undefined;
    this.driftStrikes = 0;
    // Reuse decoded PCM on a pause, short loop or speed change. A seek
    // outside this pair of windows evicts them in sync().
    for (const clips of this.windows.values()) this.unschedule(clips);
    this.onLoading(false);
  }

  close(): void {
    StemMixer.active.delete(this);
    this.stop();
    this.windows.clear();
    for (const stem of this.stems.values()) stem.gain.disconnect();
    this.masterGain.disconnect();
    this.limiter?.disconnect();
    void this.ctx.close();
  }

  // Called by the transport and by timeupdate while the tab is in the background.
  sync(): void {
    if (this.audio.seeking || this.audio.ended || !Number.isFinite(this.audio.duration)) return;
    const time = this.ctx.currentTime;
    const offset = this.audio.currentTime;
    const rate = this.audio.playbackRate;
    const clock = this.clock;
    if (clock) {
      if (rate !== clock.rate) {
        this.stop();
      } else {
        const drift = Math.abs(clock.offset + (time - clock.time) * rate - offset);
        if (drift > DRIFT_HARD_SEC) {
          this.stop();
        } else if (drift > DRIFT_SOFT_SEC) {
          if (++this.driftStrikes >= 2) this.stop();
        } else {
          this.driftStrikes = 0;
        }
      }
    }
    if (this.pending) return;
    if (!this.clock && !this.audio.paused && this.audio.readyState >= 3) {
      this.clock = { time, offset, rate };
    }
    const first = Math.floor(offset / WINDOW_SEC) * WINDOW_SEC;
    for (const [start, clips] of this.windows) {
      if (start < first || start > first + WINDOW_SEC) {
        this.unschedule(clips);
        this.windows.delete(start);
      }
    }
    for (const start of [first, first + WINDOW_SEC]) {
      if (start >= this.audio.duration || (start > first && !this.clock)) break;
      const clips = this.windows.get(start) ?? new Map<Stem, Clip>();
      this.windows.set(start, clips);
      const missing = [...this.stems.values()].filter(s => s.volume && !clips.has(s));
      if (!missing.length) {
        this.schedule(start, clips);
        continue;
      }
      const request = new AbortController();
      this.pending = request;
      this.onLoading(start === first);
      void Promise.all(missing.map(async stem => {
        const buffer = await readClip(this.ctx, stem, this.revision, start, request.signal);
        if (!request.signal.aborted) clips.set(stem, { buffer });
      })).then(() => {
        if (request.signal.aborted) return;
        this.pending = undefined;
        this.sync();
      }).catch(() => {
        if (!request.signal.aborted) this.onError();
      });
      return;
    }
    this.onLoading(false);
  }
}

import { HEADER_BYTES } from './pcm';

// Keep two short windows per audible part instead of decoding six complete
// songs into float buffers. The server already supports PCM byte ranges.
const WINDOW_SEC = 8;
const LEAD_SEC = 0.015;

interface Stem {
  name: string;
  gain: GainNode;
  volume: number;
  format?: { rate: number; channels: number; frames: number };
}

interface Clip {
  buffer: AudioBuffer;
  source?: AudioBufferSourceNode;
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

async function readClip(ctx: AudioContext, stem: Stem, revision: number, start: number,
                        signal: AbortSignal): Promise<AudioBuffer> {
  if (!stem.format) {
    const header = new DataView(await readRange(stem.name, revision, 0, HEADER_BYTES - 1, signal));
    const channels = header.getUint16(22, true);
    const rate = header.getUint32(24, true);
    const frames = header.getUint32(40, true) / (2 * channels);
    if (header.getUint32(0) !== 0x52494646 || header.getUint32(36) !== 0x64617461 ||
        header.getUint16(20, true) !== 1 || header.getUint16(34, true) !== 16 ||
        !channels || channels > 32 || !Number.isInteger(frames) || rate < 8000 || rate > 192000) {
      throw new Error('Unsupported stem format');
    }
    stem.format = { channels, rate, frames };
  }
  const { channels, rate, frames } = stem.format;
  const first = start * rate;
  const count = Math.min(frames - first, WINDOW_SEC * rate);
  if (count <= 0) throw new Error('Stem shorter than the recording');
  const offset = HEADER_BYTES + first * channels * 2;
  const data = new DataView(await readRange(stem.name, revision, offset,
    offset + count * channels * 2 - 1, signal));
  const buffer = ctx.createBuffer(channels, count, rate);
  for (let channel = 0; channel < channels; ++channel) {
    const samples = buffer.getChannelData(channel);
    for (let frame = 0; frame < count; ++frame) {
      samples[frame] = data.getInt16((frame * channels + channel) * 2, true) / 32768;
    }
  }
  return buffer;
}

export class StemMixer {
  private stems = new Map<string, Stem>();
  private windows = new Map<number, Map<Stem, Clip>>();
  private pending?: AbortController;
  private clock?: { time: number; offset: number; rate: number };

  constructor(
    private ctx: AudioContext,
    private audio: HTMLAudioElement,
    private revision: number,
    private onLoading: (loading: boolean) => void,
    private onError: () => void,
  ) {}

  setVolume(name: string, volume: number): void {
    let stem = this.stems.get(name);
    if (!stem) {
      const gain = this.ctx.createGain();
      gain.gain.value = volume;
      gain.connect(this.ctx.destination);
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
      source.connect(stem.gain);
      source.start(when, skip);
      clip.source = source;
    }
  }

  private unschedule(clips: Map<Stem, Clip>): void {
    for (const clip of clips.values()) {
      clip.source?.stop();
      clip.source?.disconnect();
      clip.source = undefined;
    }
  }

  stop(): void {
    this.pending?.abort();
    this.pending = undefined;
    this.clock = undefined;
    // Reuse decoded PCM on a pause, short loop or speed change. A seek
    // outside this pair of windows evicts them in sync().
    for (const clips of this.windows.values()) this.unschedule(clips);
    this.onLoading(false);
  }

  close(): void {
    this.stop();
    this.windows.clear();
    for (const stem of this.stems.values()) stem.gain.disconnect();
    void this.ctx.close();
  }

  // Called by the transport and by timeupdate while the tab is in the background.
  sync(): void {
    if (this.audio.seeking || this.audio.ended || !Number.isFinite(this.audio.duration)) return;
    const time = this.ctx.currentTime;
    const offset = this.audio.currentTime;
    const rate = this.audio.playbackRate;
    const clock = this.clock;
    if (clock && (rate !== clock.rate ||
        Math.abs(clock.offset + (time - clock.time) * rate - offset) > 0.09)) {
      this.stop();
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

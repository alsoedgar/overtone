import type { LyricLine, VocalPhrase } from './types';

export type { LyricLine, VocalPhrase };

interface SpeechRecognitionAlternativeLike {
  transcript: string;
  confidence: number;
}

interface SpeechRecognitionResultLike {
  readonly isFinal: boolean;
  readonly length: number;
  [index: number]: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionResultListLike {
  readonly length: number;
  [index: number]: SpeechRecognitionResultLike;
}

interface SpeechRecognitionEventLike extends Event {
  readonly resultIndex: number;
  readonly results: SpeechRecognitionResultListLike;
}

interface SpeechRecognitionErrorEventLike extends Event {
  readonly error: string;
  readonly message?: string;
}

interface SpeechRecognitionLike extends EventTarget {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((ev: SpeechRecognitionErrorEventLike) => void) | null;
  onend: (() => void) | null;
  onstart: (() => void) | null;
  start(): void;
  stop(): void;
  abort(): void;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionLike;

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

function roundCenti(sec: number): number {
  const safe = Number.isFinite(sec) && sec > 0 ? sec : 0;
  return Math.round(safe * 100) / 100;
}

export function formatLrcTimestamp(sec: number): string {
  const totalCs = Math.max(0, Math.round((Number.isFinite(sec) ? sec : 0) * 100));
  const min = Math.floor(totalCs / 6000);
  const remCs = totalCs % 6000;
  const wholeSec = Math.floor(remCs / 100);
  const cs = remCs % 100;
  return `[${String(min).padStart(2, '0')}:${String(wholeSec).padStart(2, '0')}.${String(cs).padStart(2, '0')}]`;
}

const LRC_TAG_RE = /\[(\d{1,3}):(\d{1,2})(?:[.:](\d{1,3}))?\]/g;

export function parseLrc(text: string): LyricLine[] {
  const lines: LyricLine[] = [];
  const rawRows = text.replace(/\r\n?/g, '\n').split('\n');

  for (const row of rawRows) {
    const timestamps: number[] = [];
    let lastEnd = 0;
    LRC_TAG_RE.lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = LRC_TAG_RE.exec(row)) !== null) {
      const minutes = Number(match[1]);
      const seconds = Number(match[2]);
      const fracRaw = match[3] ?? '';
      let frac = 0;
      if (fracRaw.length === 1) frac = Number(fracRaw) / 10;
      else if (fracRaw.length === 2) frac = Number(fracRaw) / 100;
      else if (fracRaw.length === 3) frac = Number(fracRaw) / 1000;
      if (Number.isFinite(minutes) && Number.isFinite(seconds) && Number.isFinite(frac)) {
        timestamps.push(roundCenti(minutes * 60 + seconds + frac));
      }
      lastEnd = match.index + match[0].length;
    }
    if (!timestamps.length) continue;
    const lyricText = row.slice(lastEnd).trim();
    if (!lyricText) continue;
    for (const time_sec of timestamps) {
      lines.push({ time_sec, text: lyricText });
    }
  }

  lines.sort((a, b) => a.time_sec - b.time_sec);
  return lines;
}

export function formatLrc(lines: LyricLine[], title?: string): string {
  const out: string[] = [];
  const cleanTitle = title?.replace(/[\r\n[\]]+/g, ' ').trim();
  if (cleanTitle) out.push(`[ti:${cleanTitle}]`);

  const sorted = lines
    .filter((l) => l.text.trim().length > 0 && Number.isFinite(l.time_sec))
    .slice()
    .sort((a, b) => a.time_sec - b.time_sec);

  for (const line of sorted) {
    out.push(`${formatLrcTimestamp(line.time_sec)}${line.text.trim()}`);
  }
  return out.join('\n');
}

export function formatPlainLyrics(lines: LyricLine[]): string {
  return lines
    .map((l) => l.text.trim())
    .filter((t) => t.length > 0)
    .join('\n');
}

export function alignLinesToPhrases(
  rawLines: string[],
  phrases: VocalPhrase[],
  durationSec: number,
): LyricLine[] {
  const cleaned = rawLines.map((l) => l.trim()).filter((l) => l.length > 0);
  if (!cleaned.length) return [];

  const validPhrases = phrases
    .filter(
      (p) =>
        Number.isFinite(p.start_sec) &&
        Number.isFinite(p.end_sec) &&
        p.end_sec > p.start_sec,
    )
    .map((p) => ({ start_sec: Math.max(0, p.start_sec), end_sec: p.end_sec }))
    .sort((a, b) => a.start_sec - b.start_sec);

  if (!validPhrases.length) {
    const span = Number.isFinite(durationSec) && durationSec > 0 ? durationSec : cleaned.length * 3.5;
    const step = span / cleaned.length;
    return cleaned.map((text, i) => ({
      time_sec: roundCenti(i * step),
      end_sec: roundCenti((i + 1) * step),
      text,
    }));
  }

  const n = cleaned.length;
  const m = validPhrases.length;

  if (n === m) {
    return cleaned.map((text, i) => ({
      time_sec: roundCenti(validPhrases[i].start_sec),
      end_sec: roundCenti(validPhrases[i].end_sec),
      text,
    }));
  }

  if (n < m) {
    return cleaned.map((text, i) => {
      const startIdx = Math.floor((i * m) / n);
      const endIdx = Math.max(startIdx, Math.floor(((i + 1) * m) / n) - 1);
      return {
        time_sec: roundCenti(validPhrases[startIdx].start_sec),
        end_sec: roundCenti(validPhrases[endIdx].end_sec),
        text,
      };
    });
  }

  // More lyric lines than detected phrases: allocate proportionally to phrase duration.
  const durations = validPhrases.map((p) => Math.max(0.2, p.end_sec - p.start_sec));
  const totalDur = durations.reduce((acc, d) => acc + d, 0);
  const counts = durations.map(() => 1);
  let remaining = n - m;

  while (remaining > 0) {
    let bestIdx = 0;
    let bestScore = -1;
    for (let i = 0; i < m; i++) {
      const target = (durations[i] / totalDur) * n;
      const deficit = target - counts[i];
      if (deficit > bestScore) {
        bestScore = deficit;
        bestIdx = i;
      }
    }
    counts[bestIdx] += 1;
    remaining -= 1;
  }

  const result: LyricLine[] = [];
  let cursor = 0;
  for (let i = 0; i < m; i++) {
    const phrase = validPhrases[i];
    const count = counts[i];
    const step = (phrase.end_sec - phrase.start_sec) / count;
    for (let j = 0; j < count && cursor < n; j++, cursor++) {
      result.push({
        time_sec: roundCenti(phrase.start_sec + j * step),
        end_sec: roundCenti(phrase.start_sec + (j + 1) * step),
        text: cleaned[cursor],
      });
    }
  }
  return result;
}

// Find the last cue that has started. Explicit ends preserve instrumental
// gaps, while LRC files commonly specify just the start of each line.
export function captionAt(lines: LyricLine[], sec: number): { current: number; next: number } {
  let lo = 0;
  let hi = lines.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (lines[mid].time_sec <= sec) lo = mid + 1;
    else hi = mid;
  }
  const cue = lines[lo - 1];
  const ended = cue && cue.end_sec !== undefined && cue.end_sec > cue.time_sec && sec >= cue.end_sec;
  return { current: ended ? -1 : lo - 1, next: lo };
}

export interface LiveCaptionOptions {
  lang?: string;
  getTimestampSec: () => number;
  onInterim: (text: string) => void;
  onFinal: (line: LyricLine) => void;
  onError: (message: string) => void;
  onStateChange: (running: boolean) => void;
}

export class LiveCaptionEngine {
  private recognition: SpeechRecognitionLike | null = null;
  private running = false;
  private restartTimer = 0;
  private opts: LiveCaptionOptions | null = null;
  private pendingStartSec: number | null = null;

  static isSupported(): boolean {
    return getSpeechRecognitionCtor() !== null;
  }

  isSupported(): boolean {
    return getSpeechRecognitionCtor() !== null;
  }

  isRunning(): boolean {
    return this.running;
  }

  start(opts: LiveCaptionOptions): boolean {
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      opts.onError(
        'Browser speech recognition is unavailable here. Use Chrome or Edge for live captions, or stamp/import lyrics manually.',
      );
      opts.onStateChange(false);
      return false;
    }

    this.stop();
    this.opts = opts;
    this.running = true;
    this.pendingStartSec = null;

    const rec = new Ctor();
    rec.lang = opts.lang || 'en-US';
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 1;

    rec.onresult = (ev) => {
      if (!this.running || !this.opts) return;
      let interim = '';
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        const res = ev.results[i];
        const transcript = (res[0]?.transcript ?? '').trim();
        if (!transcript) continue;
        if (res.isFinal) {
          const ts = roundCenti(this.pendingStartSec ?? this.opts.getTimestampSec());
          this.pendingStartSec = null;
          this.opts.onInterim('');
          this.opts.onFinal({ time_sec: ts, text: transcript });
        } else {
          if (this.pendingStartSec === null) {
            this.pendingStartSec = this.opts.getTimestampSec();
          }
          interim = interim ? `${interim} ${transcript}` : transcript;
        }
      }
      if (interim) this.opts.onInterim(interim);
    };

    rec.onerror = (ev) => {
      if (!this.running || !this.opts) return;
      const code = ev.error;
      if (code === 'no-speech' || code === 'aborted') {
        return;
      }
      if (code === 'not-allowed' || code === 'service-not-allowed') {
        this.running = false;
        this.clearRestartTimer();
        this.recognition = null;
        this.opts.onError('Microphone permission is required for live captions.');
        this.opts.onStateChange(false);
        return;
      }
      if (code === 'audio-capture') {
        this.running = false;
        this.clearRestartTimer();
        this.recognition = null;
        this.opts.onError('No microphone found for live captions.');
        this.opts.onStateChange(false);
        return;
      }
      this.opts.onError(`Live captions error: ${code}`);
    };

    rec.onend = () => {
      if (!this.running || !this.opts) {
        return;
      }
      this.clearRestartTimer();
      this.restartTimer = window.setTimeout(() => {
        if (!this.running || !this.recognition) return;
        try {
          this.recognition.start();
        } catch {
          // Ignore InvalidStateError if already restarting.
        }
      }, 150);
    };

    this.recognition = rec;
    try {
      rec.start();
      opts.onStateChange(true);
      return true;
    } catch (err) {
      this.running = false;
      this.recognition = null;
      opts.onError(`Could not start live captions: ${(err as Error).message}`);
      opts.onStateChange(false);
      return false;
    }
  }

  stop(): void {
    const wasRunning = this.running;
    this.running = false;
    this.pendingStartSec = null;
    this.clearRestartTimer();
    const rec = this.recognition;
    this.recognition = null;
    if (rec) {
      rec.onresult = null;
      rec.onerror = null;
      rec.onend = null;
      try {
        rec.stop();
      } catch {
        // Ignore stop errors when already stopped.
      }
    }
    if (wasRunning && this.opts) {
      this.opts.onInterim('');
      this.opts.onStateChange(false);
    }
  }

  private clearRestartTimer(): void {
    if (this.restartTimer) {
      window.clearTimeout(this.restartTimer);
      this.restartTimer = 0;
    }
  }
}

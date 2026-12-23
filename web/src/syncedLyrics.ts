import { parseLrc, type LyricLine } from './captions';

let retryAfter = 0;

function key(text: string): string {
  return text.normalize('NFKC').toLowerCase().replace(/[’‘]/g, "'").replace(/\s+/g, ' ').trim();
}

// Remove presentation labels, but retain version names such as "live",
// "remix" and "acoustic". Those recordings can have different timings.
function identify(title: string, artist: string): [string, string] {
  const name = title.trim().replace(/\.(?:mp3|wav|m4a|flac|ogg|opus|webm)$/i, '')
    .replace(/(?:\s*[(\[]\s*(?:official\s+)?(?:music video|audio|visuali[sz]er|lyrics?|lyric video|video)\s*[)\]])+$/i, '')
    .trim();
  const channel = artist.replace(/\s+-\s+Topic$/i, '').trim();
  const parts = /^(.+?)\s+[-–—]\s+(.+)$/.exec(name);
  if (parts && (!channel || key(parts[1]) === key(channel.replace(/VEVO$/i, '')))) {
    return [parts[2].trim(), parts[1].trim()];
  }
  return [name, channel];
}

function timedLines(lrc: string, duration: number): LyricLine[] {
  // Blank timestamps end the preceding phrase during instrumental breaks.
  const marked = lrc.replace(/^([ \t]*(?:\[\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?\][ \t]*)+)$/gm, '$1\u0000');
  const cues = parseLrc(marked);
  if (cues.length > 2000) return [];
  const lines: LyricLine[] = [];
  const encoder = new TextEncoder();
  for (const cue of cues) {
    const previous = lines[lines.length - 1];
    if (cue.text === '\u0000') {
      if (previous && !previous.end_sec && cue.time_sec > previous.time_sec) {
        previous.end_sec = Math.min(duration, cue.time_sec);
      }
      continue;
    }
    if (cue.time_sec >= duration || encoder.encode(cue.text).length > 400) return [];
    if (previous?.time_sec === cue.time_sec) {
      if (previous.text !== cue.text) return [];
      continue;
    }
    lines.push(cue);
  }
  return lines;
}

// https://lrclib.net/docs.txt — one signature lookup, no audio or credentials.
export async function lookupSyncedLyrics(
  title: string, artist: string, album: string, duration: number, signal: AbortSignal,
): Promise<LyricLine[]> {
  signal.throwIfAborted();
  const [track, performer] = identify(title, artist);
  if (!track || !performer || !Number.isFinite(duration) || duration < 1 || duration > 3600 ||
      Date.now() < retryAfter || [track, performer, album].some(s => s.length > 256 || /[\\\r\n]|:\/\//.test(s))) {
    return [];
  }
  const query = new URLSearchParams({
    track_name: track, artist_name: performer, duration: String(Math.round(duration)),
  });
  if (album.trim()) query.set('album_name', album.trim());
  const controller = new AbortController();
  const cancel = () => controller.abort();
  const timeout = setTimeout(cancel, 5000);
  signal.addEventListener('abort', cancel, { once: true });
  try {
    const response = await fetch('https://lrclib.net/api/get?' + query, {
      signal: controller.signal, credentials: 'omit', referrerPolicy: 'no-referrer', redirect: 'error',
      headers: { 'Lrclib-Client': 'Overtone v0.4.0 (https://github.com/alsoedgar/overtone)' },
    });
    if (response.status === 429 || response.status === 503) {
      const seconds = Number(response.headers.get('Retry-After'));
      retryAfter = Date.now() + (seconds > 0 ? seconds : 60) * 1000;
    }
    if (!response.ok || !response.headers.get('content-type')?.includes('application/json')) return [];
    const record = await response.json();
    if (!record || record.instrumental !== false ||
        typeof record.trackName !== 'string' || key(record.trackName) !== key(track) ||
        typeof record.artistName !== 'string' || key(record.artistName) !== key(performer) ||
        (album.trim() && (typeof record.albumName !== 'string' || key(record.albumName) !== key(album))) ||
        !Number.isFinite(record.duration) || Math.abs(record.duration - duration) > 2 ||
        typeof record.syncedLyrics !== 'string' || record.syncedLyrics.length > 128000) return [];
    return timedLines(record.syncedLyrics, duration);
  } catch {
    signal.throwIfAborted();
    return [];
  } finally {
    clearTimeout(timeout);
    signal.removeEventListener('abort', cancel);
  }
}

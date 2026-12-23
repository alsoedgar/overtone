export interface ApiResponse<T> {
  ok: boolean;
  status: number;
  data: T | null;
  error?: string;
}

export async function apiFetch<T>(
  url: string,
  opts: RequestInit = {},
): Promise<ApiResponse<T>> {
  const headers = new Headers(opts.headers);
  const method = (opts.method ?? 'GET').toUpperCase();
  if (method !== 'GET' && method !== 'HEAD') {
    headers.set('X-Overtone-Request', '1');
  }
  const resp = await fetch(url, { ...opts, headers });
  const ct = resp.headers.get('content-type') ?? '';
  let data: T | null = null;
  if (ct.includes('json')) {
    try {
      data = (await resp.json()) as T;
    } catch {
      data = null;
    }
  }
  const maybeErr =
    data && typeof data === 'object' && 'error' in data
      ? String((data as { error?: unknown }).error ?? '')
      : undefined;
  return { ok: resp.ok, status: resp.status, data, error: maybeErr };
}

export function safeExternalHref(raw: string | undefined): string | null {
  if (!raw) return null;
  try {
    const u = new URL(raw.trim());
    if (u.protocol === 'https:' || u.protocol === 'http:') return u.href;
  } catch {
    return null;
  }
  return null;
}

// Normalize shared links locally. Never forward query parameters to the player
// or use the supplied host as an iframe source.
export function spotifyShareUrl(input: string): string | null {
  const value = input.trim();
  const uri = /^spotify:(track|episode|album|playlist):([A-Za-z0-9]{15,32})$/i.exec(value);
  const share = /^(?:https?:\/\/)?open\.spotify\.com\/(?:intl-[a-z]{2,3}(?:-[a-z]{2,4})?\/)?(?:embed\/)?(track|episode|album|playlist)\/([a-z0-9]{15,32})\/?(?:[?#].*)?$/i.exec(value);
  const match = uri ?? share;
  return match ? 'https://open.spotify.com/' + match[1].toLowerCase() + '/' + match[2] : null;
}

export function spotifyEmbedUrl(link?: string): string | null {
  const match = /^https:\/\/open\.spotify\.com\/(track|episode|album|playlist)\/([A-Za-z0-9]{15,32})$/.exec(link ?? '');
  return match ? 'https://open.spotify.com/embed/' + match[1] + '/' + match[2] : null;
}

export function isEmbeddableSpotifyInput(raw: string): boolean {
  const share = spotifyShareUrl(raw);
  return share !== null && spotifyEmbedUrl(share) !== null;
}

export function youtubeWatchUrl(raw: string): string | null {
  const value = raw.trim();
  if (!value || /\s/.test(value)) return null;
  const candidate = /^[a-z][a-z0-9+.-]*:\/\//i.test(value) ? value : 'https://' + value;
  let u: URL;
  try {
    u = new URL(candidate);
  } catch {
    return null;
  }
  if (u.protocol !== 'https:' && u.protocol !== 'http:') return null;
  const host = u.hostname.toLowerCase();
  const isValidId = (id: string | null): id is string => !!id && /^[A-Za-z0-9_-]{11}$/.test(id);
  const path = u.pathname.endsWith('/') && u.pathname.length > 1
    ? u.pathname.slice(0, -1)
    : u.pathname;
  if (host === 'youtu.be') {
    const id = path.slice(1);
    return isValidId(id) ? 'https://www.youtube.com/watch?v=' + id : null;
  }
  if (host === 'youtube-nocookie.com' || host === 'www.youtube-nocookie.com') {
    const m = /^\/(?:embed|v)\/([A-Za-z0-9_-]{11})$/.exec(path);
    return m ? 'https://www.youtube.com/watch?v=' + m[1] : null;
  }
  if (host === 'youtube.com' || host === 'www.youtube.com' ||
      host === 'm.youtube.com' || host === 'music.youtube.com') {
    if (path === '/watch') {
      const id = u.searchParams.get('v');
      return isValidId(id) ? 'https://www.youtube.com/watch?v=' + id : null;
    }
    const m = /^\/(?:shorts|live|embed|v)\/([A-Za-z0-9_-]{11})$/.exec(path);
    return m ? 'https://www.youtube.com/watch?v=' + m[1] : null;
  }
  return null;
}

export function formatTime(sec: number): string {
  const t = Math.max(0, Math.round((Number(sec) || 0) * 10));
  const m = Math.floor(t / 600);
  const s = Math.floor(t / 10) % 60;
  const d = t % 10;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${d}`;
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

const NOTE_NAMES = [
  'C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B',
];

export function midiName(midi: number): string {
  const n = Math.round(Number(midi) || 0);
  return `${NOTE_NAMES[((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1}`;
}

export function midiToHz(midi: number, a4 = 440): number {
  return a4 * Math.pow(2, (midi - 69) / 12);
}

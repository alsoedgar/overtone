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

export function buildYouTubeSearchUrl(query: string): string {
  return `https://www.youtube.com/results?search_query=${encodeURIComponent(query.trim())}`;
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

import './styles.css';
import { describeDevices } from './devices';
import { decodeLocalFile, encodeWavPcm16, MAX_UPLOAD } from './pcm';
import { lookupSyncedLyrics } from './syncedLyrics';
import { setupKaraoke } from './karaoke';
import { setupLearn } from './learn';
import { setupSpotifyLibrary } from './spotifyLibrary';
import { StemMixer } from './stemMixer';
import { pairedAudio } from './pairedAudio';
import { setupHome, showLinkPanel } from './home';
import './shell.css';
import './studio.css';
import { renderScoreView as renderCompactScore } from './compactScore';
import {
  apiFetch,
  spotifyEmbedUrl,
  spotifyShareUrl,
  clamp,
  formatTime,
  midiName,
  midiToHz,
  safeExternalHref,
} from './api';
import {
  LiveCaptionEngine,
  alignLinesToPhrases,
  captionAt,
  formatLrc,
  formatPlainLyrics,
  parseLrc,
} from './captions';
import {
  LiveTranscriptTracker,
  YinPitchDetector,
  formatPositionLabel,
  formatPositionShort,
  mapPitchToPosition,
  type LivePitchInfo,
} from './livePitch';
import { FallingTileVisualizer, type RollMode } from './pianoRoll';
import { PipelineVisualizer } from './pipelineViz';
import {
  playbackTick,
  resolveNoteBends,
  scorePosition,
  secToTick,
  summarizeBend,
  tickToSec,
  type RenderedScoreMetrics,
} from './scoreTiming';
import { ScoreSynthEngine, type PlaybackSourceMode } from './synth';
import { StudioVisualizer, TrackWaveform } from './viz';
import type {
  AnalysisSnapshot,
  DominantFreq,
  ImportUrlLink,
  ImportUrlResponse,
  LyricLine,
  LyricsResponse,
  PipelineInfo,
  ProgressSnapshot,
  ScoreData,
  ScoreNoteEvent,
  ScoreViewMode,
  ServerStatus,
  StemMetric,
  TabNote,
  TrackSummary,
  TracksResponse,
  VocalPhrase,
} from './types';

const ALL_STEM_NAMES = ['vocals', 'guitar', 'piano', 'bass', 'drums', 'other'] as const;
const STEM_ICONS = {
  vocals: 'M9 5a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0ZM5 11a7 7 0 0 0 14 0m-7 7v4m-4 0h8',
  guitar: 'M12 9l7-7 3 3-7 7c1 4-3 4-4 7-3 7-13-3-7-7 3-1 4-5 8-3Zm-3 5 1 1m2-3 7-7',
  piano: 'M3 5h18v14H3ZM9 5v14m6-14v14M8 5v8h2V5m4 0v8h2V5',
  bass: 'M7 16V6l13-3v12M7 9l13-3M7 16a3 2.6 0 1 1-6 0 3 2.6 0 0 1 6 0Zm13-1a3 2.6 0 1 1-6 0 3 2.6 0 0 1 6 0Z',
  drums: 'M3 10q9-4 18 0v9q-9 4-18 0Zm0 0q9 4 18 0M5 3l6 6m8-7-5 7M4 12l4 8 4-7 4 7 4-8',
  other: 'M12 3Q13 11 21 12 13 13 12 21 11 13 3 12 11 11 12 3ZM19 2v5m-2-2.5h4',
};
const PROVIDER_LABELS: Record<string, string> = {
  youtube: 'YouTube',
  soundcloud: 'SoundCloud',
  bandcamp: 'Bandcamp',
  vimeo: 'Vimeo',
  spotify: 'Spotify',
  direct: 'Direct URL',
};
const ALLOWED_EXT_RE = /\.(wav|mp3|flac|ogg|opus|m4a|webm)$/i;

interface UrlMetadataResult extends ImportUrlResponse {
  album?: string;
  author_name?: string;
  author_url?: string;
  oembed?: boolean;
  suggested_command?: string;
  ffmpeg_missing?: boolean;
}

const state = {
  sessionRev: -1,
  durationSec: 0,
  bpm: 120,
  refA4: 440,
  stem: 'mix',
  availableStems: ['mix', 'vocals', 'bass', 'drums', 'other'] as string[],
  playbackMode: 'original' as PlaybackSourceMode,
  masterVolume: 0.8,
  masterMuted: false,
  scoreView: 'both' as ScoreViewMode,
  capo: 0,
  score: null as ScoreData | null,
  metrics: {
    measureWidth: 280,
    startX: 110,
    ticksPerMeasure: 16,
    totalMeasures: 1,
    outOfRangeCount: 0,
  } as RenderedScoreMetrics,
  selIdx: -1,
  dirty: false,
  undoStack: [] as TabNote[][],
  redoStack: [] as TabNote[][],
  loopA: null as number | null,
  loopB: null as number | null,
  loopOn: false,
  isScrubbing: false,
  snapInFlight: false,
  lastSnapFetch: 0,
  peakHold: new Map<string, { val: number; time: number }>(),
  meterWidths: new Map<string, number>(),
  lastPeaks: undefined as number[] | undefined,
  wfHasData: false,
  oscHasData: false,
  activeChordIdx: -1,
  chordButtons: [] as HTMLButtonElement[],
  hpnReady: false,
  hpnLast: '',
  studioMixer: null as StemMixer | null,
  studioMixerRev: -1,
  studioMixerFailedRev: -1,
  rafId: 0,
  synthTimers: [] as number[],
  editedPlaying: false,
  liveStream: null as MediaStream | null,
  liveCtx: null as AudioContext | null,
  liveSrc: null as MediaStreamAudioSourceNode | null,
  liveAnalyser: null as AnalyserNode | null,
  liveMonitorGain: null as GainNode | null,
  liveRaf: 0,
  liveMode: null as 'mic' | 'tab' | null,
  liveTrackMuted: false,
  liveSilentSinceMs: 0,
  liveEndHandler: null as (() => void) | null,
  monitorOn: false,
  liveTranscribeOn: true,
  lastPitchMs: 0,
  recActive: false,
  recSource: 'mic' as 'mic' | 'tab',
  recOwnsStream: false,
  recChunks: [] as Float32Array[][],
  recTotal: 0,
  recSr: 44100,
  recCtx: null as AudioContext | null,
  recSrc: null as MediaStreamAudioSourceNode | null,
  recAnalyser: null as AnalyserNode | null,
  recMonitorGain: null as GainNode | null,
  recProc: null as ScriptProcessorNode | null,
  recSilentGain: null as GainNode | null,
  recStream: null as MediaStream | null,
  recRaf: 0,
  recTrackMuted: false,
  recSilentSinceMs: 0,
  recEndHandler: null as (() => void) | null,
  recTimerId: 0,
  recStartMs: 0,
  recBlob: null as Blob | null,
  recBlobUrl: null as string | null,
  recBlobDurationSec: 0,
  recBlobSource: null as 'mic' | 'tab' | null,
  recPreviewPlaying: false,
  lastModeBadgeKey: '',
  progressTimer: 0,
  progressHideTimer: 0,
  progressInFlight: false,
  progressStartMs: 0,
  progressFallbackLabel: '',
  lyricLines: [] as LyricLine[],
  vocalPhrases: [] as VocalPhrase[],
  activeLyricIdx: -1,
  nextLyricIdx: -1,
  captionsVisible: true,
  captionJob: 0,
  captionEngineAvailable: false,
  captionEnglishOnly: false,
  captionStemUserChosen: false,
  transcribingTrack: false,
  useBrowserDecoder: false,
  spotifyUrl: '',
  spotifyMeta: null as UrlMetadataResult | null,
  spotifyMetaReqId: 0,
  view: 'home',
  lyricRowEls: [] as HTMLButtonElement[],
  liveCaptionsOn: false,
  lyricsEditorOpen: false,
  lyricsSaveTimer: 0,
  lyricsDirtySave: false,
  captionClockStartMs: 0,
  tracks: [] as TrackSummary[],
  activeTrackId: '',
  activeMeta: {
    title: '',
    artist: '',
    album: '',
    thumbnailUrl: '',
    sourceUrl: '',
    provider: '',
    key: '',
  },
  rollMode: 'all' as RollMode,
  rollArrangeMode: false,
  rollPlaying: false,
  rollSolo: false,
  rollLastSec: 0,
  stemPresence: {} as Record<string, boolean>,
  pipelineInfo: null as PipelineInfo | null,
  separatorName: '',
  transcriberName: '',
  devices: describeDevices({}),
  sampleRate: 44100,
  lastSnapshot: null as AnalysisSnapshot | null,
  lastWaveformArr: null as Float32Array | number[] | null,
  pipelineVizCollapsed: false,
  playbackLastNoteKey: '',
  playbackPrevSec: -1,
  playbackLastScrollMs: 0,
  previewCtx: null as AudioContext | null,
};

const yinDetector = new YinPitchDetector();
const liveTracker = new LiveTranscriptTracker(40);
const synthEngine = new ScoreSynthEngine();
const captionEngine = new LiveCaptionEngine();

function getPipelineValues(): { instrument: string; separator: string; transcriber: string } {
  return {
    instrument: el<HTMLSelectElement>('selInstrument').value || 'guitar',
    separator: el<HTMLSelectElement>('selSeparator').value || 'hpss',
    transcriber: el<HTMLSelectElement>('selTranscriber').value || 'poly',
  };
}

function el<K extends HTMLElement>(id: string): K {
  return document.getElementById(id) as K;
}

const audioEl = el<HTMLAudioElement>('audioEl');
const recPreviewAudio = el<HTMLAudioElement>('recPreviewAudio');
const wfCanvas = el<HTMLCanvasElement>('waterfall');
const oscCanvas = el<HTMLCanvasElement>('waveform');
const pianoRollCanvas = el<HTMLCanvasElement>('pianoRollCanvas');
const pipelineVizCanvas = el<HTMLCanvasElement>('pipelineVizCanvas');
const visualizer = new StudioVisualizer(wfCanvas, oscCanvas);
const trackWave = new TrackWaveform(el<HTMLCanvasElement>('trackWave'));
const pipelineViz = new PipelineVisualizer(pipelineVizCanvas);

function playPreviewNote(midi: number): void {
  try {
    const AudioCtor = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtor) return;
    if (!state.previewCtx) state.previewCtx = new AudioCtor();
    const ctx = state.previewCtx;
    if (ctx.state === 'suspended') void ctx.resume();
    const now = ctx.currentTime;
    const freq = midiToHz(midi, state.refA4);

    const master = ctx.createGain();
    master.gain.setValueAtTime(0.0001, now);
    master.gain.linearRampToValueAtTime(0.18, now + 0.012);
    master.gain.exponentialRampToValueAtTime(0.045, now + 0.14);
    master.gain.exponentialRampToValueAtTime(0.0001, now + 0.58);

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(Math.min(5200, freq * 6.5), now);
    filter.frequency.exponentialRampToValueAtTime(Math.max(480, freq * 2.1), now + 0.45);

    const tri = ctx.createOscillator();
    tri.type = 'triangle';
    tri.frequency.setValueAtTime(freq, now);
    const triGain = ctx.createGain();
    triGain.gain.value = 0.65;

    const sine = ctx.createOscillator();
    sine.type = 'sine';
    sine.frequency.setValueAtTime(freq, now);
    const sineGain = ctx.createGain();
    sineGain.gain.value = 0.45;

    tri.connect(triGain);
    sine.connect(sineGain);
    triGain.connect(filter);
    sineGain.connect(filter);
    filter.connect(master);
    master.connect(ctx.destination);

    tri.start(now);
    sine.start(now);
    tri.stop(now + 0.62);
    sine.stop(now + 0.62);
  } catch {
    // Ignore audio preview errors when blocked by browser policy.
  }
}

const pianoRoll = new FallingTileVisualizer(pianoRollCanvas, {
  onKeyClick: (midi) => playPreviewNote(midi),
  onSeek: (sec) => seekTo(sec),
});

function makeSvgIcon(pathData: string, viewBox: string, fillMode: 'fill' | 'stroke', size = 12): SVGSVGElement {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('width', String(size));
  svg.setAttribute('height', String(size));
  svg.setAttribute('viewBox', viewBox);
  svg.setAttribute('aria-hidden', 'true');
  const p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  p.setAttribute('d', pathData);
  if (fillMode === 'fill') {
    svg.setAttribute('fill', 'currentColor');
  } else {
    svg.setAttribute('fill', 'none');
    p.setAttribute('stroke', 'currentColor');
    p.setAttribute('stroke-width', '1.8');
    p.setAttribute('stroke-linecap', 'round');
    p.setAttribute('stroke-linejoin', 'round');
  }
  svg.appendChild(p);
  return svg;
}

function makeExternalLinkIcon(size = 13): SVGSVGElement {
  return makeSvgIcon(
    'M14 5h5v5M19 5l-9 9M10 6H7a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h9a2 2 0 0 0 2-2v-3',
    '0 0 24 24',
    'stroke',
    size,
  );
}

function prefersReducedMotion(): boolean {
  return typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

function setPlayButtonState(playing: boolean): void {
  document.body.classList.toggle('playing', playing);
  const btn = el<HTMLButtonElement>('btnPlay');
  while (btn.firstChild) btn.removeChild(btn.firstChild);
  const icon = playing
    ? makeSvgIcon('M2.5 2h2.5v8H2.5zM7 2h2.5v8H7z', '0 0 12 12', 'fill')
    : makeSvgIcon('M2.5 1.5l8 4.5-8 4.5V1.5z', '0 0 12 12', 'fill');
  const label = document.createElement('span');
  label.id = 'playLabel';
  label.textContent = playing ? 'Pause' : 'Play';
  btn.setAttribute('aria-label', playing ? 'Pause audio' : 'Play audio');
  btn.append(icon, label);
}

function clearEl(node: HTMLElement): void {
  while (node.firstChild) node.removeChild(node.firstChild);
}

let noticeTimer = 0;

function setNotice(
  text: string,
  tone: 'info' | 'ok' | 'warn' | 'err' = 'info',
  links?: ImportUrlLink[],
  extraAction?: { label: string; onClick: () => void },
  suggestedCommand?: string,
): void {
  const box = el('statusNotice');
  window.clearTimeout(noticeTimer);
  if (tone === 'ok' && !links?.length && !extraAction && !suggestedCommand) {
    noticeTimer = window.setTimeout(() => box.classList.add('hidden'), 5000);
  }
  box.className = `notice ${tone}`;
  el('noticeText').textContent = text;
  const actions = el('noticeActions');
  clearEl(actions);
  if (extraAction) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = extraAction.label;
    btn.addEventListener('click', extraAction.onClick);
    actions.appendChild(btn);
  }
  if (suggestedCommand) {
    const cmd = document.createElement('code');
    cmd.className = 'notice-cmd';
    cmd.textContent = suggestedCommand;
    cmd.title = 'Click to copy command';
    cmd.style.cssText =
      'font-family:var(--mono,ui-monospace,monospace);font-size:12px;padding:3px 7px;border-radius:4px;border:1px solid var(--hairline-strong,currentColor);cursor:pointer;user-select:all';
    cmd.addEventListener('click', () => {
      if (navigator.clipboard?.writeText) {
        void navigator.clipboard
          .writeText(suggestedCommand)
          .then(() => {
            cmd.title = 'Copied!';
          })
          .catch(() => {});
      }
    });
    actions.appendChild(cmd);
  }
  if (links) {
    for (const item of links) {
      const href = safeExternalHref(item.url);
      if (!href) continue;
      const a = document.createElement('a');
      a.className = 'btn-link';
      a.href = href;
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      a.textContent = item.label;
      actions.appendChild(a);
    }
  }
}

let spotifyLibrary: ReturnType<typeof setupSpotifyLibrary>;
let karaoke: ReturnType<typeof setupKaraoke>;

function syncKaraoke(): void {
  karaoke?.update(state.sessionRev, state.availableStems, state.lyricLines, state.durationSec);
}

function clearSourceCard(): void {
  state.spotifyMetaReqId += 1;
  const card = el('sourceCard');
  delete card.dataset.spotifyUrl;
  clearEl(card);
  card.classList.remove('is-youtube');
  card.classList.add('hidden');
}

function applySpotifyMetaToActive(link: string, meta?: UrlMetadataResult | null): void {
  if (!meta) return;
  const artist = (meta.artist || meta.author_name || '').trim();
  const album = (meta.album || '').trim();
  const thumb = safeExternalHref(meta.thumbnail_url) ?? '';
  if (artist) state.activeMeta.artist = artist;
  if (album) state.activeMeta.album = album;
  if (thumb) state.activeMeta.thumbnailUrl = thumb;
  if (link) {
    state.activeMeta.sourceUrl = link;
    state.activeMeta.provider = 'spotify';
  }
  renderNowPlayingCard();
}

async function linkSpotify(url: string, rev: number, meta?: UrlMetadataResult | null): Promise<void> {
  try {
    const res = await apiFetch('/api/tracks/spotify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url, session_rev: rev }),
    });
    if (rev !== state.sessionRev) return;
    if (!res.ok) {
      setNotice(res.error || 'Could not link Spotify. Restart the updated server.', 'warn');
      return;
    }
    state.spotifyUrl = url;
    const current = state.tracks.find((track) => track.id === state.activeTrackId);
    if (current) current.spotify_url = url;
    if (url) {
      applySpotifyMetaToActive(url, meta ?? (state.spotifyMeta?.official_url === url ? state.spotifyMeta : null));
    } else {
      state.spotifyMeta = null;
      if (state.activeMeta.provider === 'spotify') {
        state.activeMeta.provider = '';
        state.activeMeta.sourceUrl = '';
      }
      renderNowPlayingCard();
    }
    el('openReference').classList.toggle('hidden', !url);
    clearSourceCard();
    setDrawer('');
    setNotice(url ? 'Spotify player linked to this track.' : 'Spotify link removed.', 'ok');
  } catch {
    setNotice('The studio could not save the Spotify link.', 'warn');
  }
}

function updateSpotifyCardDetails(body: HTMLElement, d: UrlMetadataResult): void {
  let coverRow = body.querySelector('.source-cover-row') as HTMLElement | null;
  const thumb = safeExternalHref(d.thumbnail_url);
  const heading = body.querySelector('h2') as HTMLElement | null;
  const metaLine = body.querySelector('.source-meta-line') as HTMLElement | null;
  if (heading) {
    heading.textContent = d.title || 'Spotify player';
  }
  const artist = (d.artist || d.author_name || '').trim();
  const album = (d.album || '').trim();
  const detailParts = [artist, album].filter(Boolean);
  if (metaLine) {
    metaLine.textContent = detailParts.join(' · ');
    metaLine.hidden = detailParts.length === 0;
  }
  if (thumb && !coverRow) {
    coverRow = document.createElement('div');
    coverRow.className = 'source-cover-row';
    const img = document.createElement('img');
    img.src = thumb;
    img.alt = '';
    img.addEventListener('error', () => img.remove());
    const textWrap = document.createElement('div');
    if (heading) textWrap.appendChild(heading);
    if (metaLine) textWrap.appendChild(metaLine);
    coverRow.append(img, textWrap);
    body.prepend(coverRow);
  } else if (thumb && coverRow) {
    const existingImg = coverRow.querySelector('img');
    if (existingImg) {
      existingImg.src = thumb;
    } else {
      const img = document.createElement('img');
      img.src = thumb;
      img.alt = '';
      img.addEventListener('error', () => img.remove());
      coverRow.prepend(img);
    }
  }
}

function renderSpotifyCard(d: UrlMetadataResult): void {
  const link = safeExternalHref(d.official_url);
  const src = spotifyEmbedUrl(link ?? undefined);
  if (!src || !link) {
    setNotice('Use a Spotify track, episode, album or playlist link.', 'warn');
    return;
  }
  state.spotifyMeta = { ...d, official_url: link };
  spotifyLibrary.save(link, d.title);
  audioEl.pause();
  synthEngine.stop();
  recPreviewAudio.pause();
  stopRollPlay();
  stopEdited();
  setPlayButtonState(false);
  const card = el('sourceCard');
  clearEl(card);
  card.classList.remove('is-youtube');
  card.dataset.spotifyUrl = link;
  const player = document.createElement('iframe');
  player.src = src;
  player.title = d.title ? 'Spotify · ' + d.title : 'Spotify player';
  player.allow = 'autoplay; encrypted-media; fullscreen; picture-in-picture';
  player.allowFullscreen = true;
  player.classList.toggle('collection', /\/(album|playlist)\//.test(src));
  player.referrerPolicy = 'strict-origin-when-cross-origin';
  const body = document.createElement('div');
  const heading = document.createElement('h2');
  heading.textContent = d.title || 'Spotify player';
  const metaLine = document.createElement('p');
  metaLine.className = 'source-meta-line';
  metaLine.hidden = true;
  const help = document.createElement('p');
  help.textContent = 'Spotify provides playback only. Choose your copy of the recording for analysis and karaoke.';
  const actions = document.createElement('div');
  actions.className = 'source-actions';
  const choose = document.createElement('button');
  choose.type = 'button';
  choose.className = 'btn-primary';
  choose.textContent = 'Load matching audio';
  const remember = document.createElement('input');
  remember.type = 'checkbox';
  const rememberLabel = document.createElement('label');
  rememberLabel.className = 'remember-audio';
  rememberLabel.append(remember, 'Keep a copy of my next file in this browser for this link');
  choose.onclick = () => {
    const picker = document.createElement('input');
    picker.type = 'file';
    picker.accept = el<HTMLInputElement>('fileInput').accept;
    picker.onchange = () => {
      const file = picker.files?.[0];
      const latestMeta = state.spotifyMeta?.official_url === link ? state.spotifyMeta : d;
      if (file) void uploadBlob(file, file.name, link, latestMeta, remember.checked);
    };
    picker.click();
  };
  const pair = document.createElement('button');
  pair.type = 'button';
  const attached = state.spotifyUrl === link;
  pair.textContent = attached ? 'Unlink' : 'Pair with current track';
  pair.title = state.activeMeta.title;
  pair.hidden = !state.durationSec;
  const rev = state.sessionRev;
  pair.onclick = () => {
    const latestMeta = state.spotifyMeta?.official_url === link ? state.spotifyMeta : d;
    void linkSpotify(attached ? '' : link, rev, latestMeta);
  };
  const open = document.createElement('a');
  open.className = 'btn-link';
  open.href = link;
  open.target = '_blank';
  open.rel = 'noopener noreferrer';
  open.append('Open in Spotify', makeExternalLinkIcon(13));
  const dismiss = document.createElement('button');
  dismiss.type = 'button';
  dismiss.className = 'btn-ghost';
  dismiss.textContent = 'Close';
  dismiss.onclick = clearSourceCard;
  actions.append(choose, pair, open, dismiss);
  const otherTracks = state.tracks.filter((track) =>
    track.duration_sec > 0 && track.id !== state.activeTrackId && !track.spotify_url);
  if (otherTracks.length && !attached) {
    const picker = document.createElement('select');
    picker.setAttribute('aria-label', 'Choose an analyzed recording to pair');
    picker.add(new Option('Pair from library…', ''));
    for (const track of otherTracks) picker.add(new Option(track.title, track.id));
    picker.onchange = async () => {
      const id = picker.value;
      if (!id) return;
      const meta = state.spotifyMeta;
      picker.disabled = true;
      try {
        await selectTrack(id);
        if (state.activeTrackId !== id) return;
        if (state.view === 'home') showView('analysis');
        await linkSpotify(link, state.sessionRev, meta);
      } catch {
        setNotice('Could not load the selected recording.', 'warn');
      } finally {
        picker.disabled = false;
      }
    };
    actions.insertBefore(picker, open);
  }
  const match = state.tracks.find((track) => track.spotify_url === link && track.duration_sec > 0);
  const useTrack = document.createElement('button');
  useTrack.type = 'button';
  useTrack.className = 'btn-primary';
  if (attached || match) {
    help.textContent = 'This link has a matching recording in the studio. Open it for notes, stems and karaoke.';
    useTrack.textContent = 'Open analyzed track';
    useTrack.onclick = async () => {
      if (!attached && match) {
        await selectTrack(match.id);
        if (state.activeTrackId !== match.id) return;
      }
      clearSourceCard();
      showView('analysis');
    };
    actions.prepend(useTrack);
  }
  void pairedAudio(link).then((file) => {
    if (!file || !actions.isConnected) return;
    if (!attached && !match) {
      help.textContent = 'Your saved recording is ready for analysis and karaoke: ' + file.name;
      useTrack.textContent = 'Analyze saved audio';
      useTrack.title = file.name;
      useTrack.onclick = async () => {
        useTrack.disabled = true;
        await uploadBlob(file, file.name, link, state.spotifyMeta);
        useTrack.disabled = false;
      };
      actions.prepend(useTrack);
    }
    const forget = document.createElement('button');
    forget.type = 'button';
    forget.textContent = 'Forget saved audio';
    forget.onclick = async () => {
      try {
        await pairedAudio(link, null);
        if (!attached && !match) useTrack.remove();
        if (!attached && !match) help.textContent = 'Choose your copy of the recording for analysis and karaoke.';
        forget.remove();
      } catch {
        setNotice('Could not delete the browser copy.', 'warn');
      }
    };
    actions.append(forget);
  }).catch(() => { rememberLabel.hidden = true; });
  body.append(heading, metaLine, help, actions, rememberLabel);
  updateSpotifyCardDetails(body, d);
  card.append(player, body);
  card.classList.remove('hidden');
  card.scrollIntoView({ block: 'nearest' });
}

async function fetchSpotifyMetadata(link: string): Promise<void> {
  const reqId = ++state.spotifyMetaReqId;
  try {
    const pipe = getPipelineValues();
    const res = await apiFetch<UrlMetadataResult>('/api/import-url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        input: link,
        confirm_rights: false,
        instrument: pipe.instrument,
        separator: pipe.separator,
        transcriber: pipe.transcriber,
      }),
    });
    if (reqId !== state.spotifyMetaReqId) return;
    if (
      res.data &&
      (res.data.title || res.data.artist || res.data.author_name || res.data.thumbnail_url)
    ) {
      const merged: UrlMetadataResult = {
        ...(state.spotifyMeta?.official_url === link ? state.spotifyMeta : {}),
        ...res.data,
        official_url: link,
      };
      state.spotifyMeta = merged;
      spotifyLibrary.save(link, merged.title);
      const card = el('sourceCard');
      if (!card.classList.contains('hidden') && card.dataset.spotifyUrl === link) {
        const iframe = card.querySelector('iframe');
        if (iframe && merged.title) iframe.title = 'Spotify · ' + merged.title;
        const body = card.querySelector('div');
        if (body) updateSpotifyCardDetails(body, merged);
      }
      if (state.spotifyUrl === link) {
        applySpotifyMetaToActive(link, merged);
      }
    }
    if (!res.ok) {
      console.warn(
        'Spotify metadata unavailable (HTTP %d): %s',
        res.status,
        res.error || res.data?.error || 'unknown error',
      );
      const card = el('sourceCard');
      if (!card.classList.contains('hidden') && card.dataset.spotifyUrl === link) {
        const metaLine = card.querySelector('.source-meta-line') as HTMLElement | null;
        if (metaLine && metaLine.hidden) {
          metaLine.textContent = 'Metadata unavailable; player ready below.';
          metaLine.hidden = false;
        }
      }
    }
  } catch {
    // Offline or server unavailable; embed still works cleanly.
  }
}

function renderYouTubePreviewCard(
  d: UrlMetadataResult,
  links: ImportUrlLink[],
  reason?: string,
): void {
  const card = el('sourceCard');
  clearEl(card);
  delete card.dataset.spotifyUrl;
  card.classList.add('is-youtube');

  const thumbUrl = safeExternalHref(d.thumbnail_url);
  if (thumbUrl) {
    const img = document.createElement('img');
    img.className = 'source-yt-thumb';
    img.src = thumbUrl;
    img.alt = d.title ? `Thumbnail for ${d.title}` : 'YouTube thumbnail';
    img.addEventListener('error', () => {
      img.remove();
      card.classList.remove('is-youtube');
    });
    card.appendChild(img);
  } else {
    card.classList.remove('is-youtube');
  }

  const body = document.createElement('div');
  const heading = document.createElement('h2');
  heading.textContent = d.title || 'YouTube preview';
  body.appendChild(heading);

  const artist = (d.artist || d.author_name || '').trim();
  if (artist) {
    const metaLine = document.createElement('p');
    metaLine.className = 'source-meta-line';
    metaLine.textContent = artist;
    body.appendChild(metaLine);
  }

  const help = document.createElement('p');
  help.textContent =
    reason || 'Audio download is unavailable right now. Open on YouTube and capture tab audio, or upload a local file.';
  body.appendChild(help);

  const actions = document.createElement('div');
  actions.className = 'source-actions';

  const captureBtn = document.createElement('button');
  captureBtn.type = 'button';
  captureBtn.className = 'btn-primary';
  captureBtn.textContent = 'Capture Tab Audio';
  captureBtn.addEventListener('click', () => void startLive('tab'));
  actions.appendChild(captureBtn);

  const ytHref = safeExternalHref(d.official_url || d.source_url);
  if (ytHref) {
    const openYt = document.createElement('a');
    openYt.className = 'btn-link';
    openYt.href = ytHref;
    openYt.target = '_blank';
    openYt.rel = 'noopener noreferrer';
    openYt.append('Open on YouTube', makeExternalLinkIcon(13));
    actions.appendChild(openYt);
  } else {
    const searchLink = links.find((l) => safeExternalHref(l.url));
    if (searchLink) {
      const a = document.createElement('a');
      a.className = 'btn-link';
      a.href = safeExternalHref(searchLink.url)!;
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      a.append(searchLink.label, makeExternalLinkIcon(13));
      actions.appendChild(a);
    }
  }

  const dismiss = document.createElement('button');
  dismiss.type = 'button';
  dismiss.className = 'btn-ghost';
  dismiss.textContent = 'Close';
  dismiss.onclick = clearSourceCard;
  actions.appendChild(dismiss);

  body.appendChild(actions);
  card.appendChild(body);
  card.classList.remove('hidden');
  card.scrollIntoView({ block: 'nearest' });
}

function updateOnnxOption(
  selectId: string,
  available: boolean | undefined,
  baseLabel: string,
  fallbackValue: string,
  onnxCompiled?: boolean,
  modelFound?: boolean,
): void {
  const sel = el<HTMLSelectElement>(selectId);
  const opt = sel.querySelector('option[value="onnx"]') as HTMLOptionElement | null;
  if (!opt) return;
  if (available === false) {
    opt.disabled = true;
    if (onnxCompiled === false) {
      opt.textContent = `${baseLabel} (not built w/ ONNX)`;
    } else if (modelFound === false) {
      opt.textContent = `${baseLabel} (missing model)`;
    } else {
      opt.textContent = `${baseLabel} (not built w/ ONNX)`;
    }
    if (sel.value === 'onnx') sel.value = fallbackValue;
  } else {
    opt.disabled = false;
    opt.textContent = baseLabel;
  }
}

function updateEngineBadge(): void {
  const badge = document.getElementById('engineBadge');
  if (!badge) return;
  const info = state.pipelineInfo;
  const rawSep = (
    info?.separator ||
    state.separatorName ||
    el<HTMLSelectElement>('selSeparator').value ||
    'hpss'
  )
    .trim()
    .toLowerCase();
  let sepLabel = 'HPSS';
  if (rawSep.includes('htdemucs') && rawSep.includes('6')) {
    sepLabel = 'HTDemucs 6s';
  } else if (rawSep === 'onnx' || rawSep.includes('htdemucs')) {
    const has6 =
      state.availableStems.includes('piano') ||
      state.availableStems.includes('guitar') ||
      Object.prototype.hasOwnProperty.call(state.stemPresence, 'piano') ||
      Object.prototype.hasOwnProperty.call(state.stemPresence, 'guitar');
    sepLabel = has6 ? 'HTDemucs 6s' : 'HTDemucs';
  } else if (rawSep === 'unet' || rawSep.includes('u-net')) {
    sepLabel = 'U-Net';
  }

  const devices = state.devices;
  badge.dataset.separatorProvider = devices.separator;
  badge.dataset.transcriberProvider = devices.transcriber;
  badge.textContent = sepLabel + ' \u00b7 ' + devices.separatorLabel;
  badge.classList.toggle('is-gpu', devices.separatorGpu);
  badge.title = devices.details;
}

function updateToolStatus(st?: ServerStatus): void {
  const ffEl = el('stFfmpeg');
  const ytEl = el('stYtdlp');
  const modeEl = el('stUrlMode');
  const modeLabel = el('stUrlModeLabel');
  const onnxEl = el('stOnnx');
  const onnxLabel = el('stOnnxLabel');

  const apply = (node: HTMLElement, stateClass: 'is-ok' | 'is-warn' | 'is-off', title: string) => {
    node.classList.remove('is-ok', 'is-warn', 'is-off');
    node.classList.add(stateClass);
    node.title = title;
  };

  if (!st) {
    apply(ffEl, 'is-off', 'ffmpeg status unknown');
    apply(ytEl, 'is-off', 'yt-dlp status unknown');
    apply(modeEl, 'is-off', 'URL import status unknown');
    modeLabel.textContent = 'url: --';
    apply(onnxEl, 'is-off', 'ONNX execution provider status unknown');
    onnxLabel.textContent = 'ONNX: --';
    updateOnnxOption('selSeparator', undefined, 'ONNX (HTDemucs)', 'hpss');
    updateOnnxOption('selTranscriber', undefined, 'ONNX (Basic Pitch)', 'poly');
    updateEngineBadge();
    return;
  }

  const sepOnnxAvail =
    typeof st.onnx_sep_available === 'boolean' ? st.onnx_sep_available : st.onnx_available;
  const trOnnxAvail =
    typeof st.onnx_transcribe_available === 'boolean'
      ? st.onnx_transcribe_available
      : st.onnx_available;
  updateOnnxOption(
    'selSeparator',
    sepOnnxAvail,
    'ONNX (HTDemucs)',
    'hpss',
    st.onnx_compiled,
    st.onnx_sep_model_found,
  );
  updateOnnxOption(
    'selTranscriber',
    trOnnxAvail,
    'ONNX (Basic Pitch)',
    'poly',
    st.onnx_compiled,
    st.onnx_transcribe_model_found,
  );

  if (typeof st.ffmpeg_available === 'boolean') {
    const ffAuto = st.auto_detected_ffmpeg ? ' (auto-detected)' : '';
    apply(
      ffEl,
      st.ffmpeg_available ? 'is-ok' : 'is-warn',
      st.ffmpeg_available
        ? `ffmpeg available${ffAuto} for MP3/FLAC/OGG/M4A/WebM decoding`
        : 'No ffmpeg. Using native WAV and browser-supported formats.',
    );
  } else {
    apply(ffEl, 'is-off', 'ffmpeg availability not reported');
  }

  if (typeof st.ytdlp_available === 'boolean') {
    const ytAuto = st.auto_detected_ytdlp ? ' (auto-detected)' : '';
    apply(
      ytEl,
      st.ytdlp_available ? 'is-ok' : 'is-off',
      st.ytdlp_available
        ? `yt-dlp available${ytAuto}`
        : 'yt-dlp not found. Re-run start-overtone.bat or ./start-overtone.sh for URL import.',
    );
  } else {
    apply(ytEl, 'is-off', 'yt-dlp availability not reported');
  }

  const providersHint = st.supported_providers?.length
    ? ` (${st.supported_providers.join(', ')})`
    : '';
  if (st.ytdlp_available === false) {
    apply(
      modeEl,
      'is-warn',
      `yt-dlp is not installed. Re-run start-overtone.bat or ./start-overtone.sh for URL import, or use Tab Audio capture${providersHint}`,
    );
    modeLabel.textContent = 'url: no bin';
  } else if (st.ytdlp_allowed === false) {
    apply(
      modeEl,
      'is-off',
      `Direct URL import is disabled (--no-ytdlp). Use Tab Audio capture or Load Audio${providersHint}`,
    );
    modeLabel.textContent = 'url: off';
  } else if (st.ytdlp_available === true && st.ffmpeg_available === false) {
    apply(
      modeEl,
      'is-warn',
      `yt-dlp is available, but ffmpeg is missing. Re-run start-overtone.bat or ./start-overtone.sh to decode downloaded URL audio${providersHint}`,
    );
    modeLabel.textContent = 'url: no ffmpeg';
  } else if (st.ytdlp_available === true || st.ytdlp_allowed === true) {
    const autoHint = st.auto_detected_ytdlp ? ' (auto-detected)' : '';
    apply(modeEl, 'is-ok', `URL import ready${autoHint}${providersHint}`);
    modeLabel.textContent = 'url: ready';
  } else {
    apply(modeEl, 'is-off', 'URL import mode not reported');
    modeLabel.textContent = 'url: --';
  }

  state.devices = describeDevices(st);
  apply(onnxEl, state.devices.tone, state.devices.details);
  onnxLabel.textContent = state.devices.tool;
  el('inferenceDetails').textContent = state.devices.details;
  updatePipelineVizMeta();
}

function getCurrentPlaybackSec(): number {
  if (state.rollPlaying || state.editedPlaying || synthEngine.isPlaying) {
    return state.rollLastSec || 0;
  }
  if (state.playbackMode === 'simulated' && state.rollLastSec > 0 && audioEl.paused) {
    return state.rollLastSec;
  }
  return audioEl.currentTime || state.rollLastSec || 0;
}

function isAnyPlaybackActive(): boolean {
  return !audioEl.paused || synthEngine.isPlaying || state.editedPlaying || state.rollPlaying;
}

function normalizeInstrumentKey(raw?: string): string {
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
  return 'other';
}

function isStemDetected(name: string): boolean | undefined {
  const key = name.trim().toLowerCase();
  if (!key || key === 'mix' || key === 'all' || key === 'full') return true;
  const lookup = key === 'dropd' ? 'guitar' : key;
  if (Object.prototype.hasOwnProperty.call(state.stemPresence, lookup)) {
    return Boolean(state.stemPresence[lookup]);
  }
  if (state.availableStems.length > 0 && !state.availableStems.includes(lookup)) {
    return undefined;
  }
  return true;
}

function applyStemPresence(
  presence?: Record<string, boolean>,
  detectedList?: string[],
  snapStems?: StemMetric[],
): boolean {
  let changed = false;
  if (presence && typeof presence === 'object') {
    for (const [k, v] of Object.entries(presence)) {
      const key = k.trim().toLowerCase();
      if (!key) continue;
      const nextVal = Boolean(v);
      if (state.stemPresence[key] !== nextVal) {
        state.stemPresence[key] = nextVal;
        changed = true;
      }
    }
  }
  if (Array.isArray(detectedList) && detectedList.length > 0) {
    const set = new Set(detectedList.map((s) => s.trim().toLowerCase()));
    for (const name of ALL_STEM_NAMES) {
      if (state.availableStems.includes(name) && !Object.prototype.hasOwnProperty.call(presence ?? {}, name)) {
        const nextVal = set.has(name);
        if (state.stemPresence[name] !== nextVal) {
          state.stemPresence[name] = nextVal;
          changed = true;
        }
      }
    }
  }
  if (Array.isArray(snapStems)) {
    for (const st of snapStems) {
      if (typeof st.detected === 'boolean' && st.name) {
        const key = st.name.trim().toLowerCase();
        if (state.stemPresence[key] !== st.detected) {
          state.stemPresence[key] = st.detected;
          changed = true;
        }
      }
    }
  }
  return changed;
}

const ROLL_MODE_OPTIONS: ReadonlyArray<{ mode: RollMode; label: string }> = [
  { mode: 'piano', label: 'Piano' },
  { mode: 'guitar', label: 'Guitar' },
  { mode: 'dropd', label: 'Drop D' },
  { mode: 'bass', label: 'Bass' },
  { mode: 'ukulele', label: 'Ukulele' },
  { mode: 'vocals', label: 'Vocals' },
];

function setPianoRollArrangeMode(on: boolean, mode: RollMode): void {
  const pr = pianoRoll as unknown as {
    setArrangeMode?: (enabled: boolean) => void;
    setMode: (m: string) => void;
  };
  pr.setArrangeMode?.(on);
  pr.setMode(mode);
}

function getRollModeLabel(mode: string): string {
  return ROLL_MODE_OPTIONS.find((o) => o.mode === mode)?.label ?? mode;
}

function setPianoRollNote(text: string, isArrange = false): void {
  const noteEl = el('pianoRollNote');
  if (!text.trim()) {
    noteEl.textContent = '';
    noteEl.classList.add('hidden');
    noteEl.classList.remove('is-arrange');
  } else {
    noteEl.textContent = text;
    noteEl.classList.remove('hidden');
    noteEl.classList.toggle('is-arrange', isArrange);
  }
}

function updateCaptionStemUi(): void {
  const sel = document.getElementById('captionStem') as HTMLSelectElement | null;
  if (!sel) return;
  const vocOpt = sel.querySelector('option[value="vocals"]') as HTMLOptionElement | null;
  const vocalsExplicitlyAbsent = state.stemPresence['vocals'] === false;
  const vocalsDetected = state.stemPresence['vocals'] === true;
  if (vocOpt) {
    vocOpt.disabled = vocalsExplicitlyAbsent;
  }
  if (vocalsExplicitlyAbsent && sel.value === 'vocals') {
    sel.value = 'mix';
  } else if (!state.captionStemUserChosen) {
    sel.value = vocalsDetected ? 'vocals' : 'mix';
  }
}

function updateStemDetectionUi(): void {
  for (const name of ALL_STEM_NAMES) {
    const status = isStemDetected(name);
    const notDetected = status === false;
    const btn = document.getElementById(`stBtn-${name}`) as HTMLButtonElement | null;
    const pctEl = document.getElementById(`stPct-${name}`);
    const fillEl = document.getElementById(`stFill-${name}`);
    const peakEl = document.getElementById(`stPeak-${name}`);
    if (btn) {
      btn.classList.toggle('is-not-detected', notDetected);
      btn.disabled = notDetected;
      btn.title = notDetected ? 'Not detected in this track' : `Audition ${name} stem`;
    }
    if (notDetected) {
      if (pctEl) pctEl.textContent = 'Not detected';
      if (fillEl) fillEl.style.transform = 'scaleX(0)';
      if (peakEl) peakEl.style.transform = 'translateX(0px)';
    }
  }

  let needSwitchToMix = false;
  document.querySelectorAll('#stemSwitcher button').forEach((b) => {
    const btn = b as HTMLButtonElement;
    const stemName = btn.dataset.stem || '';
    const notDetected = stemName !== 'mix' && isStemDetected(stemName) === false;
    btn.classList.toggle('is-not-detected', notDetected);
    btn.disabled = notDetected;
    btn.title = notDetected ? 'Not detected in this track' : `Audition ${stemName}`;
    if (notDetected && stemName === state.stem) needSwitchToMix = true;
  });
  if (needSwitchToMix && state.stem !== 'mix') {
    switchStem('mix');
  }

  const scoreInstruments = new Set<string>();
  for (const n of state.score?.notes ?? []) {
    const key = normalizeInstrumentKey(n.instrument);
    if (key) scoreInstruments.add(key);
  }
  const isDropDTuning = /drop[\s_-]*d/i.test(state.score?.tuning_name ?? '');
  const isRollModePresent = (mode: string): boolean => {
    if (mode === 'all') return true;
    if (mode === 'dropd') {
      return (
        isDropDTuning &&
        (state.stemPresence['guitar'] === true ||
          scoreInstruments.has('guitar') ||
          scoreInstruments.has('dropd'))
      );
    }
    return state.stemPresence[mode] === true || scoreInstruments.has(mode);
  };

  if (state.rollArrangeMode && isRollModePresent(state.rollMode)) {
    state.rollArrangeMode = false;
    setPianoRollArrangeMode(false, state.rollMode);
    setPianoRollNote('');
  } else if (!state.rollArrangeMode && state.rollMode !== 'all' && !isRollModePresent(state.rollMode)) {
    state.rollMode = 'all';
    setPianoRollArrangeMode(false, 'all');
    setPianoRollNote('');
  }

  document.querySelectorAll('#rollModeSwitcher button').forEach((b) => {
    const btn = b as HTMLButtonElement;
    const mode = btn.dataset.rollmode || 'all';
    const label = btn.textContent?.trim() || mode;
    const present = isRollModePresent(mode);
    btn.hidden = mode !== 'all' && !present;
    btn.disabled = false;
    btn.classList.remove('is-not-detected', 'is-unseparated');
    btn.classList.toggle('is-active', !state.rollArrangeMode && mode === state.rollMode);
    btn.setAttribute('aria-pressed', String(!state.rollArrangeMode && mode === state.rollMode));
    btn.title = present ? `Show ${label}` : '';
  });

  const selArrange = document.getElementById('selRollArrange') as HTMLSelectElement | null;
  if (selArrange) {
    clearEl(selArrange);
    const placeholder = document.createElement('option');
    placeholder.value = '';
    placeholder.textContent = 'Arrange for…';
    selArrange.appendChild(placeholder);
    let arrangeCount = 0;
    for (const optDef of ROLL_MODE_OPTIONS) {
      if (!isRollModePresent(optDef.mode)) {
        const opt = document.createElement('option');
        opt.value = optDef.mode;
        opt.textContent = optDef.label;
        selArrange.appendChild(opt);
        arrangeCount += 1;
      }
    }
    selArrange.hidden = arrangeCount === 0;
    selArrange.value = state.rollArrangeMode ? state.rollMode : '';
    selArrange.classList.toggle('is-active', state.rollArrangeMode);
  }

  document.querySelectorAll<HTMLElement>('.piano-roll-legend .legend-item').forEach((item) => {
    const key = (item.dataset.legend || '').trim().toLowerCase();
    if (!key) return;
    const present = state.stemPresence[key] === true || scoreInstruments.has(key);
    item.hidden = !present;
  });

  updateCaptionStemUi();
}

function updatePipelineVizMeta(): void {
  const metaEl = el('pipelineVizMeta');
  const info = state.pipelineInfo;
  const parts: string[] = [];
  if (info?.fft_size) parts.push(`FFT ${info.fft_size}`);
  const sr = info?.sample_rate || state.sampleRate;
  if (sr > 0) parts.push(`${(sr / 1000).toFixed(sr % 1000 === 0 ? 0 : 1)} kHz`);
  const sep = (info?.separator || state.separatorName || el<HTMLSelectElement>('selSeparator').value || 'hpss').toUpperCase();
  const tr = (info?.transcriber || state.transcriberName || el<HTMLSelectElement>('selTranscriber').value || 'poly').toUpperCase();
  parts.push(sep, tr);
  parts.push(state.devices.summary);
  metaEl.textContent = parts.join(' · ');
  updateEngineBadge();
}

function updatePipelineViz(
  timeSec?: number,
  isPlayingOverride?: boolean,
  liveWaveform?: Float32Array | number[] | null,
): void {
  if (state.pipelineVizCollapsed || state.view !== 'pipeline') return;
  const info = state.pipelineInfo;
  pipelineViz.update({
    snapshot: state.lastSnapshot,
    score: state.score,
    timeSec: timeSec ?? getCurrentPlaybackSec(),
    isPlaying: isPlayingOverride ?? isAnyPlaybackActive(),
    separatorName:
      info?.separator || state.separatorName || el<HTMLSelectElement>('selSeparator').value || 'hpss',
    transcriberName:
      info?.transcriber || state.transcriberName || el<HTMLSelectElement>('selTranscriber').value || 'poly',
    deviceLabel: state.devices.summary,
    sampleRate: info?.sample_rate || state.sampleRate || 44100,
    fftSize: info?.fft_size,
    stemPresence: state.stemPresence,
    liveWaveform: liveWaveform !== undefined ? liveWaveform : state.lastWaveformArr,
  });
}

function formatProviderBadge(raw: string): string {
  const key = raw.trim().toLowerCase();
  if (!key) return '';
  return PROVIDER_LABELS[key] ?? raw.trim();
}

function renderTrackLibrary(): void {
  const section = el('trackLibrary');
  const list = el('trackLibraryList');
  clearEl(list);

  const realTracks = state.tracks.filter(
    (t) => t && t.id && !(t.title === 'No track loaded' && !(t.duration_sec > 0)),
  );
  if (!realTracks.length) {
    section.classList.add('hidden');
    return;
  }

  for (const t of realTracks) {
    const chip = document.createElement('div');
    chip.className = t.id === state.activeTrackId ? 'track-chip is-active' : 'track-chip';
    chip.setAttribute('role', 'listitem');

    const mainBtn = document.createElement('button');
    mainBtn.type = 'button';
    mainBtn.className = 'track-chip-main';
    mainBtn.setAttribute('aria-pressed', t.id === state.activeTrackId ? 'true' : 'false');
    const tipParts = [t.title];
    if (t.artist?.trim()) tipParts.push(t.artist.trim());
    if (t.duration_sec > 0) tipParts.push(formatTime(t.duration_sec));
    mainBtn.title = `Switch to ${tipParts.join(' · ')}`;

    const thumbUrl = safeExternalHref(t.thumbnail_url);
    if (thumbUrl) {
      const img = document.createElement('img');
      img.className = 'track-chip-thumb';
      img.src = thumbUrl;
      img.width = 24;
      img.height = 24;
      img.alt = '';
      img.loading = 'lazy';
      img.addEventListener('error', () => {
        img.remove();
        const dot = document.createElement('span');
        dot.className = 'track-chip-dot';
        dot.setAttribute('aria-hidden', 'true');
        mainBtn.prepend(dot);
      });
      mainBtn.appendChild(img);
    } else {
      const dot = document.createElement('span');
      dot.className = 'track-chip-dot';
      dot.setAttribute('aria-hidden', 'true');
      mainBtn.appendChild(dot);
    }

    const titleSpan = document.createElement('span');
    titleSpan.className = 'track-chip-title';
    titleSpan.textContent = t.title || 'Untitled Track';

    const durSpan = document.createElement('span');
    durSpan.className = 'track-chip-dur mono';
    durSpan.textContent = formatTime(t.duration_sec || 0);

    mainBtn.append(titleSpan, durSpan);
    mainBtn.addEventListener('click', () => {
      setDrawer('');
      if (state.view === 'home' || state.view === 'learn' || state.view === 'library') showView('analysis');
      if (t.id !== state.activeTrackId) void selectTrack(t.id);
    });

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'track-chip-del';
    delBtn.textContent = '×';
    delBtn.title = `Delete ${t.title || 'track'} from library`;
    delBtn.setAttribute('aria-label', `Delete ${t.title || 'track'}`);
    delBtn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      void deleteTrack(t.id, t.title);
    });

    chip.append(mainBtn, delBtn);
    list.appendChild(chip);
  }

  section.classList.remove('hidden');
}

function renderNowPlayingCard(): void {
  const meta = state.activeMeta;
  const card = el('nowPlayingCard');
  const art = el('trackArt');
  const thumb = safeExternalHref(meta.thumbnailUrl);
  clearEl(art);
  art.classList.remove('is-wide');
  if (thumb) {
    const image = document.createElement('img');
    image.src = thumb;
    image.alt = '';
    image.addEventListener('load', () => {
      const isWide = image.naturalHeight > 0 && image.naturalWidth / image.naturalHeight > 1.3;
      art.classList.toggle('is-wide', isWide);
    });
    image.addEventListener('error', () => {
      image.remove();
      art.classList.remove('is-wide');
    });
    art.append(image);
  }
  clearEl(card);
  const providerLabel =
    meta.provider === 'upload' || !meta.provider
      ? meta.title === 'Demo C Major'
        ? 'Demo'
        : 'Local'
      : formatProviderBadge(meta.provider);
  const bylineParts = [meta.artist.trim(), meta.album.trim()].filter(Boolean);
  if (bylineParts.length) {
    const text = document.createElement('span');
    text.textContent = bylineParts.join(' · ');
    card.append(text);
  }
  const href = safeExternalHref(meta.sourceUrl);
  if (href) {
    const chip = document.createElement('a');
    chip.className = 'provider-chip';
    chip.href = href;
    chip.target = '_blank';
    chip.rel = 'noopener noreferrer';
    chip.title = `Open on ${providerLabel}`;
    chip.append(providerLabel, makeExternalLinkIcon(11));
    card.append(chip);
  } else {
    const chip = document.createElement('span');
    chip.className = 'provider-chip';
    chip.textContent = providerLabel;
    card.append(chip);
  }
}

async function fetchTracks(): Promise<void> {
  const res = await apiFetch<TracksResponse>('/api/tracks');
  if (!res.ok || !res.data) return;
  state.tracks = Array.isArray(res.data.tracks) ? res.data.tracks : [];
  if (typeof res.data.active_id === 'string') {
    state.activeTrackId = res.data.active_id;
  }
  const active = state.tracks.find((t) => t.id === state.activeTrackId);
  if (active) {
    if (!state.activeMeta.artist && active.artist) state.activeMeta.artist = active.artist;
    if (!state.activeMeta.thumbnailUrl && active.thumbnail_url) {
      state.activeMeta.thumbnailUrl = active.thumbnail_url;
    }
    if (!state.activeMeta.sourceUrl && active.source_url) {
      state.activeMeta.sourceUrl = active.source_url;
    }
    if (!state.activeMeta.provider && active.provider) state.activeMeta.provider = active.provider;
    if (!state.activeMeta.key && active.key) state.activeMeta.key = active.key;
    renderNowPlayingCard();
  }
  renderTrackLibrary();
}

async function selectTrack(id: string): Promise<void> {
  if (!id) return;
  stopLive();
  stopLiveCaptions();
  stopRollPlay();
  stopEdited();
  audioEl.pause();
  const res = await apiFetch<ServerStatus>('/api/tracks/select', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id }),
  });
  if (!res.ok || !res.data) {
    setNotice(res.error || 'Could not switch track.', 'warn');
    return;
  }
  clearSourceCard();
  await applyStatus(res.data);
  await fetchTracks();
  setNotice(`Switched to ${res.data.track_title || 'track'}.`, 'ok');
}

async function deleteTrack(id: string, title?: string): Promise<void> {
  if (!id) return;
  const wasActive = id === state.activeTrackId;
  if (wasActive) {
    stopLive();
    stopLiveCaptions();
    stopRollPlay();
    stopEdited();
    audioEl.pause();
  }
  const res = await apiFetch<ServerStatus>('/api/tracks/delete', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id }),
  });
  if (!res.ok || !res.data) {
    setNotice(res.error || 'Could not delete track.', 'warn');
    return;
  }
  await applyStatus(res.data);
  await fetchTracks();
  setNotice(`Removed ${title || 'track'} from library.`, 'info');
}

function renderProgressUi(
  percent: number,
  stage: string,
  elapsedSec: number,
  indeterminate: boolean,
  done = false,
): void {
  const wrap = el('progressWrap');
  const clampedPct = clamp(Math.round(Number.isFinite(percent) ? percent : 0), 0, 100);
  wrap.classList.remove('hidden');
  wrap.classList.toggle('is-indeterminate', indeterminate && !done);
  wrap.classList.toggle('is-done', done);
  wrap.setAttribute('aria-valuenow', String(clampedPct));
  el('progressStage').textContent = stage || 'Working…';
  el('progressPct').textContent = `${clampedPct}%`;
  el('progressTime').textContent = `${Math.max(0, elapsedSec).toFixed(1)}s`;
  el('progressFill').style.width = `${clampedPct}%`;
}

function startProgressPolling(label: string): void {
  if (state.progressHideTimer) {
    window.clearTimeout(state.progressHideTimer);
    state.progressHideTimer = 0;
  }
  if (state.progressTimer) {
    window.clearInterval(state.progressTimer);
    state.progressTimer = 0;
  }
  state.progressStartMs = performance.now();
  state.progressFallbackLabel = label;
  state.progressInFlight = false;
  renderProgressUi(0, label, 0, true, false);

  state.progressTimer = window.setInterval(async () => {
    const fallbackElapsed = (performance.now() - state.progressStartMs) / 1000;
    if (state.progressInFlight) return;
    state.progressInFlight = true;
    try {
      const res = await apiFetch<ProgressSnapshot>('/api/progress');
      if (!state.progressTimer) return;
      if (res.ok && res.data) {
        const d = res.data;
        const pct = clamp(Number(d.percent) || 0, 0, 100);
        const stage = d.stage?.trim() || state.progressFallbackLabel || 'Working…';
        const elapsed =
          Number.isFinite(d.elapsed_sec) && d.elapsed_sec >= 0 ? d.elapsed_sec : fallbackElapsed;
        const indeterminate = pct <= 12;
        renderProgressUi(pct, stage, elapsed, indeterminate, false);
      } else {
        renderProgressUi(0, state.progressFallbackLabel, fallbackElapsed, true, false);
      }
    } catch {
      // Keep last visible state and wait for next poll.
    } finally {
      state.progressInFlight = false;
    }
  }, 180);
}

function finishProgressPolling(success: boolean): void {
  if (state.progressTimer) {
    window.clearInterval(state.progressTimer);
    state.progressTimer = 0;
  }
  if (state.progressHideTimer) {
    window.clearTimeout(state.progressHideTimer);
    state.progressHideTimer = 0;
  }
  const wrap = el('progressWrap');
  if (!success) {
    wrap.classList.add('hidden');
    wrap.classList.remove('is-indeterminate', 'is-done');
    wrap.setAttribute('aria-valuenow', '0');
    el('progressFill').style.width = '0%';
    return;
  }
  const elapsed =
    state.progressStartMs > 0 ? (performance.now() - state.progressStartMs) / 1000 : 0;
  renderProgressUi(100, 'Complete', elapsed, false, true);
  state.progressHideTimer = window.setTimeout(() => {
    state.progressHideTimer = 0;
    wrap.classList.add('hidden');
    wrap.classList.remove('is-indeterminate', 'is-done');
    wrap.setAttribute('aria-valuenow', '0');
    el('progressFill').style.width = '0%';
  }, 1400);
}

function setCapStatus(text: string, tone: 'idle' | 'ok' | 'warn' | 'err' = 'idle'): void {
  const badge = el('capStatus');
  badge.textContent = text;
  badge.className = tone === 'idle' ? 'meta-badge mono' : `meta-badge mono is-${tone}`;
}

function updateVocalPhraseCount(): void {
  const n = state.lyricLines.length;
  el('vocalPhraseCount').textContent = n ? n + ' timed lines' : '';
}

function renderLyricsList(): void {
  updateVocalPhraseCount();
  syncKaraoke();
  const host = el('lyricsList');
  clearEl(host);
  state.lyricRowEls = [];
  state.activeLyricIdx = -1;
  state.nextLyricIdx = -1;
  el('ccToggle').setAttribute('aria-pressed', String(state.captionsVisible && !!state.lyricLines.length));

  if (!state.lyricLines.length) {
    updateSyncedLyricBar(-1);
    const empty = document.createElement('div');
    empty.className = 'lyrics-empty';
    const title = document.createElement('strong');
    const description = document.createElement('p');
    const action = document.createElement('button');
    action.type = 'button';
    action.onclick = () => {
      if (!state.durationSec) setDrawer('sources');
      else {
        el<HTMLDetailsElement>('lyricTools').open = true;
        el('captionTrack').scrollIntoView({ block: 'center' });
        el('captionStem').focus({ preventScroll: true });
      }
    };
    empty.append(el('view-captions').querySelector('svg')!.cloneNode(true), title, description, action);
    host.appendChild(empty);
    updateLyricsPlaceholder();
    return;
  }

  state.lyricLines.forEach((line) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'lyric-row';
    btn.title = `Seek to ${formatTime(line.time_sec)}`;

    const tm = document.createElement('span');
    tm.className = 'lyric-time mono';
    tm.textContent = formatTime(line.time_sec);

    const txt = document.createElement('span');
    txt.className = 'lyric-text';
    txt.textContent = line.text;

    btn.append(tm, txt);
    btn.addEventListener('click', () => seekTo(line.time_sec));
    host.appendChild(btn);
    state.lyricRowEls.push(btn);
  });

  updateActiveLyric(getCurrentPlaybackSec());
}

function updateSyncedLyricBar(found: number): void {
  const current = state.lyricLines[found]?.text ?? '';
  const next = state.lyricLines[state.nextLyricIdx]?.text ?? '';
  const visible = state.captionsVisible && !!state.lyricLines.length;
  el('syncedLyricBar').classList.toggle('hidden', !visible);
  el('syncedLyricCurrent').textContent = current || '♪';
  el('syncedLyricNext').textContent = next;
  el('syncedLyricBar').setAttribute('aria-label', current || 'Open captions');
}

function updateActiveLyric(sec: number): void {
  const { current, next } = captionAt(state.lyricLines, sec);
  if (current === state.activeLyricIdx && next === state.nextLyricIdx) return;
  state.lyricRowEls[state.activeLyricIdx]?.classList.remove('is-active');
  state.activeLyricIdx = current;
  state.nextLyricIdx = next;
  updateSyncedLyricBar(current);
  const row = state.lyricRowEls[current];
  if (!row) return;
  row.classList.add('is-active');
  if (state.view === 'captions') {
    const list = el('lyricsList');
    list.scrollTop = row.offsetTop - (list.clientHeight - row.offsetHeight) / 2;
  }
}

function refreshCaptionControls(): void {
  const busy = state.transcribingTrack;
  document.body.classList.toggle('finding-lyrics', busy);
  el('lyricsList').setAttribute('aria-busy', String(busy));
  el<HTMLButtonElement>('retryLyrics').textContent = busy ? 'Cancel' : 'Find lyrics';
  el<HTMLButtonElement>('retryLyrics').disabled = !state.durationSec || state.liveCaptionsOn;
  el<HTMLButtonElement>('lookupSong').disabled = busy || !state.durationSec || state.liveCaptionsOn;
  const btn = el<HTMLButtonElement>('captionTrack');
  const ytBtn = document.getElementById('btnCaptionYoutube') as HTMLButtonElement | null;
  const lang = el<HTMLSelectElement>('selCapLang');
  const needsModel = state.captionEnglishOnly && !lang.value.startsWith('en-');
  const isYoutube = state.activeMeta.provider === 'youtube';
  btn.disabled = !state.durationSec || !state.captionEngineAvailable ||
    state.liveCaptionsOn || state.transcribingTrack || needsModel;
  btn.textContent = state.transcribingTrack ? 'Transcribing…' : 'Transcribe track';
  if (ytBtn) {
    ytBtn.hidden = !isYoutube;
    ytBtn.disabled = state.liveCaptionsOn || state.transcribingTrack || (!state.durationSec && !state.activeMeta.sourceUrl);
  }
  lang.disabled = state.transcribingTrack;
  el<HTMLSelectElement>('captionStem').disabled = state.transcribingTrack;
  el<HTMLButtonElement>('btnLiveCaptions').disabled = state.transcribingTrack;
  updateCaptionStemUi();
  let help = 'Whisper runs locally. Review sung words and timing before exporting.';
  if (!state.captionEngineAvailable) {
    help = isYoutube
      ? 'Local Whisper is unavailable. Try YouTube captions or import timed lyrics.'
      : 'Local Whisper is unavailable. See the README for setup, or import timed lyrics.';
  } else if (needsModel) {
    help = 'This model supports English only. Set up the multilingual model in the README or import timed lyrics.';
  } else if (!state.durationSec) {
    help = 'Load a track or analyze a recording first.';
  }
  el('captionHelp').textContent = help;
}

type CaptionSource = 'auto' | 'youtube' | 'whisper' | 'search';
let pendingLyrics: AbortController | undefined;

function cancelLyrics(): void {
  pendingLyrics?.abort();
  pendingLyrics = undefined;
  state.captionJob++;
  state.transcribingTrack = false;
  setCapStatus('Ready');
  refreshCaptionControls();
  updateLyricsPlaceholder();
}

function updateLyricsPlaceholder(): void {
  const empty = el('lyricsList').querySelector('.lyrics-empty');
  if (!empty) return;
  const action = empty.querySelector('button')!;
  const busy = state.transcribingTrack || state.liveCaptionsOn;
  empty.querySelector('strong')!.textContent = state.transcribingTrack
    ? el('capStatus').textContent : state.liveCaptionsOn ? 'Listening for words' : 'Follow the words as they play';
  empty.querySelector('p')!.textContent = busy
    ? 'Timed lines will appear here. You can keep listening.'
    : state.durationSec ? 'Find synced lyrics, import an LRC file or transcribe the audio on this device.'
      : 'Choose a track to transcribe or import your own lyrics.';
  action.hidden = busy;
  action.textContent = state.durationSec ? 'Transcription settings' : 'Add audio';
}

function autoCaption(rev: number): void {
  if (rev !== state.sessionRev || !state.durationSec || state.lyricLines.length ||
      state.lyricsEditorOpen || state.liveCaptionsOn || state.transcribingTrack ||
      !el<HTMLInputElement>('autoLyrics').checked) return;
  void getLyrics('auto');
}

async function getLyrics(source: CaptionSource): Promise<void> {
  if (!state.durationSec || state.transcribingTrack || state.liveCaptionsOn) return;
  if (state.lyricsEditorOpen) {
    setNotice('Save or close the lyric editor first.', 'warn');
    return;
  }
  const rev = state.sessionRev;
  const job = ++state.captionJob;
  const controller = new AbortController();
  pendingLyrics = controller;
  const original = state.lyricLines;
  const meta = state.activeMeta;
  const current = () => job === state.captionJob && rev === state.sessionRev &&
    original === state.lyricLines && !state.lyricsEditorOpen && !state.liveCaptionsOn;
  const language = el<HTMLSelectElement>('selCapLang').value.split('-')[0];
  const stage = (text: string) => {
    setCapStatus(text, 'ok');
    updateLyricsPlaceholder();
  };
  state.transcribingTrack = true;
  refreshCaptionControls();
  try {
    let lines: LyricLine[] = [];
    let label = 'LRCLIB';
    const search = source === 'search';
    const linked = state.spotifyMeta?.official_url === state.spotifyUrl ? state.spotifyMeta : null;
    const publicSong = ['youtube', 'soundcloud', 'bandcamp', 'vimeo'].includes(meta.provider);
    if (search || (source === 'auto' && el<HTMLInputElement>('onlineLyrics').checked &&
        (publicSong || linked?.title))) {
      stage('Looking for synced lyrics');
      lines = await lookupSyncedLyrics(
        search ? el<HTMLInputElement>('lookupTitle').value : linked?.title || meta.title,
        search ? el<HTMLInputElement>('lookupArtist').value : meta.artist,
        search ? '' : meta.album, state.durationSec, controller.signal,
      ).catch(() => []);
    }
    if (!current()) return;
    const candidates: Array<'youtube' | 'vocals' | 'mix'> = [];
    if (source === 'youtube' || (source === 'auto' && meta.provider === 'youtube')) {
      candidates.push('youtube');
    }
    if (source === 'whisper' || (source === 'auto' && state.captionEngineAvailable &&
        (!state.captionEnglishOnly || language === 'en'))) {
      const stem = el<HTMLSelectElement>('captionStem').value === 'vocals' ? 'vocals' : 'mix';
      candidates.push(stem);
      if (source === 'auto' && stem === 'vocals') candidates.push('mix');
    }
    let error = '';
    for (const stem of candidates) {
      if (lines.length || !current()) break;
      const youtube = stem === 'youtube';
      label = youtube ? 'YouTube' : 'Whisper';
      stage(youtube ? 'Checking subtitles' : stem === 'vocals' ? 'Transcribing vocals' : 'Transcribing audio');
      const path = youtube ? '/api/captions/youtube' : '/api/captions';
      const opts = {
        method: 'POST', signal: controller.signal,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_rev: rev, language, ...(youtube ? { source_url: meta.sourceUrl } : { stem }) }),
      };
      let response = await apiFetch<LyricsResponse>(path, opts);
      // The native worker may still be finishing the previous song.
      for (let wait = 0; response.status === 409 && current() && wait < 60; wait++) {
        stage('Waiting for transcription');
        await new Promise(resolve => window.setTimeout(resolve, 2000));
        if (!current()) return;
        response = await apiFetch<LyricsResponse>(path, opts);
      }
      if (!current()) return;
      if (response.ok && response.data?.session_rev === rev) {
        lines = response.data.lines.filter(line => line.text?.trim() && Number.isFinite(line.time_sec));
      }
      error = response.error || '';
    }
    if (!current()) return;
    if (!lines.length) {
      setCapStatus(search ? 'No exact match' : 'No lyrics found', 'warn');
      if (search || source !== 'auto' || state.view === 'captions') {
        setNotice(error || 'Try the artist and title under Lyrics sources, or import timed lyrics.', 'info');
      }
      return;
    }
    if (original.length && !window.confirm('Replace the existing lyrics with lines from ' + label + '?')) {
      setCapStatus('Original kept');
      return;
    }
    state.captionsVisible = true;
    await saveLyrics(lines, label);
  } catch {
    if (current()) setCapStatus('Connection lost', 'warn');
  } finally {
    if (job === state.captionJob) {
      pendingLyrics = undefined;
      state.transcribingTrack = false;
      refreshCaptionControls();
      updateLyricsPlaceholder();
    }
  }
}

function getCaptionTimestampSec(): number {
  if (state.rollPlaying || state.editedPlaying) return getCurrentPlaybackSec();
  if (!audioEl.paused || (audioEl.currentTime > 0 && !state.liveCtx && !state.recActive)) {
    return audioEl.currentTime || 0;
  }
  if (state.recActive && state.recStartMs > 0) {
    return Math.max(0, (performance.now() - state.recStartMs) / 1000);
  }
  if (state.captionClockStartMs > 0) {
    return Math.max(0, (performance.now() - state.captionClockStartMs) / 1000);
  }
  return audioEl.currentTime || 0;
}

function applyLyricsPayload(data: LyricsResponse | null | undefined): void {
  if (!data) return;
  state.lyricLines = Array.isArray(data.lines)
    ? data.lines
        .filter((l) => typeof l?.text === 'string' && l.text.trim().length > 0)
        .map((l) => ({
          time_sec: Math.max(0, Number(l.time_sec) || 0),
          ...(typeof l.end_sec === 'number' && Number.isFinite(l.end_sec)
            ? { end_sec: l.end_sec }
            : {}),
          text: l.text.trim(),
        }))
        .sort((a, b) => a.time_sec - b.time_sec)
    : [];
  if (Array.isArray(data.vocal_phrases)) {
    state.vocalPhrases = data.vocal_phrases.filter(
      (p) =>
        Number.isFinite(p?.start_sec) &&
        Number.isFinite(p?.end_sec) &&
        p.end_sec > p.start_sec,
    );
  }
  updateVocalPhraseCount();
  renderLyricsList();
}

async function fetchLyrics(): Promise<void> {
  const res = await apiFetch<LyricsResponse>('/api/lyrics');
  if (res.ok && res.data && res.data.session_rev === state.sessionRev) {
    applyLyricsPayload(res.data);
  }
}

async function saveLyrics(lines: LyricLine[], statusLabel?: string): Promise<boolean> {
  const activeJob = state.captionJob;
  const payload = lines
    .filter((l) => l.text.trim().length > 0)
    .map((l) => ({
      time_sec: Math.max(0, Number(l.time_sec) || 0),
      ...(typeof l.end_sec === 'number' && Number.isFinite(l.end_sec)
        ? { end_sec: l.end_sec }
        : {}),
      text: l.text.trim(),
    }))
    .sort((a, b) => a.time_sec - b.time_sec);

  const rev = state.sessionRev;
  const res = await apiFetch<LyricsResponse>('/api/lyrics', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ lines: payload, session_rev: rev }),
  });
  if (rev !== state.sessionRev || activeJob !== state.captionJob) return false;
  if (!res.ok || !res.data) {
    setCapStatus('Save failed', 'err');
    setNotice(res.error || `Could not save lyrics (HTTP ${res.status}).`, 'warn');
    return false;
  }
  state.lyricsDirtySave = false;
  applyLyricsPayload(res.data);
  if (statusLabel) {
    setCapStatus(statusLabel, 'ok');
  } else if (state.liveCaptionsOn) {
    setCapStatus('Listening', 'ok');
  } else {
    setCapStatus('Saved', 'ok');
  }
  return true;
}

function scheduleLyricsSave(): void {
  state.lyricsDirtySave = true;
  if (state.lyricsSaveTimer) window.clearTimeout(state.lyricsSaveTimer);
  state.lyricsSaveTimer = window.setTimeout(() => {
    state.lyricsSaveTimer = 0;
    void saveLyrics(state.lyricLines, state.liveCaptionsOn ? 'Listening' : 'Saved');
  }, 900);
}

function flushLyricsSave(): void {
  if (state.lyricsSaveTimer) {
    window.clearTimeout(state.lyricsSaveTimer);
    state.lyricsSaveTimer = 0;
  }
  if (state.lyricsDirtySave) {
    void saveLyrics(state.lyricLines, 'Saved');
  }
}

function setLyricsEditorOpen(open: boolean): void {
  if (open && state.transcribingTrack) cancelLyrics();
  state.lyricsEditorOpen = open;
  const editor = el('lyricsEditor');
  const btn = el<HTMLButtonElement>('btnLyricsEdit');
  editor.classList.toggle('hidden', !open);
  btn.classList.toggle('is-active', open);
  btn.setAttribute('aria-expanded', open ? 'true' : 'false');
  if (open) {
    const area = el<HTMLTextAreaElement>('lyricsTextarea');
    area.value = state.lyricLines.length ? formatLrc(state.lyricLines) : '';
    area.focus();
  }
}

function parseEditorTextToLines(raw: string): { lines: LyricLine[]; usedLrc: boolean } {
  const parsed = parseLrc(raw);
  if (parsed.length > 0) return { lines: parsed, usedLrc: true };
  const plainLines = raw.replace(/\r\n?/g, '\n').split('\n');
  const aligned = alignLinesToPhrases(plainLines, state.vocalPhrases, state.durationSec);
  return { lines: aligned, usedLrc: false };
}

function stampLyricLine(): void {
  const input = el<HTMLInputElement>('lyricStampInput');
  const text = input.value.trim();
  if (!text) {
    input.focus();
    return;
  }
  if (state.transcribingTrack) cancelLyrics();
  const time_sec = Math.round(getCaptionTimestampSec() * 100) / 100;
  const next = state.lyricLines.concat([{ time_sec, text }]).sort((a, b) => a.time_sec - b.time_sec);
  state.lyricLines = next;
  input.value = '';
  renderLyricsList();
  void saveLyrics(next, `Stamped @ ${formatTime(time_sec)}`);
}

function stopLiveCaptions(): void {
  if (state.liveCaptionsOn || captionEngine.isRunning()) {
    captionEngine.stop();
  }
  state.liveCaptionsOn = false;
  state.captionClockStartMs = 0;
  const btn = el<HTMLButtonElement>('btnLiveCaptions');
  btn.classList.remove('is-active');
  btn.setAttribute('aria-pressed', 'false');
  btn.textContent = 'Caption mic';
  const interim = el('capInterim');
  interim.textContent = '';
  interim.classList.add('hidden');
  flushLyricsSave();
  setCapStatus('Idle', 'idle');
}

function toggleLiveCaptions(): void {
  if (state.liveCaptionsOn || captionEngine.isRunning()) {
    stopLiveCaptions();
    return;
  }
  if (!captionEngine.isSupported()) {
    setCapStatus('Unsupported', 'warn');
    setNotice(
      'Live Captions use the browser Web Speech API, which is not available in this browser. Try Chrome or Edge, or use Stamp Line, Edit / Align, or Import .lrc.',
      'warn',
    );
    return;
  }
  const lang = el<HTMLSelectElement>('selCapLang').value || 'en-US';
  state.captionClockStartMs = performance.now();
  captionEngine.start({
    lang,
    getTimestampSec: getCaptionTimestampSec,
    onInterim: (text) => {
      const box = el('capInterim');
      if (text) {
        box.textContent = text;
        box.classList.remove('hidden');
      } else {
        box.textContent = '';
        box.classList.add('hidden');
      }
    },
    onFinal: (line) => {
      state.lyricLines = state.lyricLines.concat([line]).sort((a, b) => a.time_sec - b.time_sec);
      renderLyricsList();
      scheduleLyricsSave();
    },
    onError: (msg) => {
      setCapStatus('Error', 'err');
      setNotice(msg, 'warn');
    },
    onStateChange: (running) => {
      state.liveCaptionsOn = running;
      refreshCaptionControls();
      const btn = el<HTMLButtonElement>('btnLiveCaptions');
      btn.classList.toggle('is-active', running);
      btn.setAttribute('aria-pressed', running ? 'true' : 'false');
      btn.textContent = running ? 'Stop mic captions' : 'Caption mic';
      if (running) {
        setCapStatus('Listening', 'ok');
      } else {
        el('capInterim').textContent = '';
        el('capInterim').classList.add('hidden');
        setCapStatus('Idle', 'idle');
      }
    },
  });
}

function downloadTextFile(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function cloneTabs(arr: TabNote[]): TabNote[] {
  return arr.map((n) => ({ ...n }));
}

function buildStemList(): void {
  el('fullMix').setAttribute('aria-pressed', String(state.stem === 'mix'));
  const host = el('stemsList');
  clearEl(host);
  const shown = ALL_STEM_NAMES.filter((s) => state.availableStems.includes(s));
  for (const name of shown) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'stem-btn';
    btn.id = `stBtn-${name}`;
    btn.classList.toggle('is-active', name === state.stem);
    btn.setAttribute('aria-label', `Audition ${name} stem`);
    btn.addEventListener('click', () => switchStem(name));

    const top = document.createElement('div');
    top.className = 'stem-top';
    const label = document.createElement('span');
    label.className = 'stem-name';
    label.textContent = name[0].toUpperCase() + name.slice(1);
    label.prepend(makeSvgIcon(STEM_ICONS[name], '0 0 24 24', 'stroke'));
    const val = document.createElement('span');
    val.className = 'stem-val mono';
    val.id = `stPct-${name}`;
    val.textContent = '0%';
    top.append(label, val);

    const meter = document.createElement('div');
    meter.className = 'meter';
    meter.id = `stMeter-${name}`;
    const fill = document.createElement('div');
    fill.className = 'meter-fill';
    fill.id = `stFill-${name}`;
    fill.style.background = 'var(--stem-' + name + ')';
    const peak = document.createElement('div');
    peak.className = 'meter-peak';
    peak.id = `stPeak-${name}`;
    meter.append(fill, peak);

    btn.append(top, meter);
    host.appendChild(btn);
  }
  document.querySelectorAll('#stemSwitcher button').forEach((b) => {
    const stemName = (b as HTMLButtonElement).dataset.stem || '';
    const ok = stemName === 'mix' || state.availableStems.includes(stemName);
    b.classList.toggle('hidden', !ok);
    b.classList.toggle('is-active', stemName === state.stem);
  });
  updateStemDetectionUi();
}

function cacheMeterWidths(): void {
  for (const name of ALL_STEM_NAMES) {
    const m = document.getElementById(`stMeter-${name}`);
    if (m) state.meterWidths.set(name, m.clientWidth);
  }
}

function clearWaterfall(): void {
  state.lastPeaks = undefined;
  state.wfHasData = false;
  state.oscHasData = false;
  visualizer.clear();
}

function drawWaterfall(
  fftDb: number[] | undefined,
  freqs?: DominantFreq[],
  maxHz?: number,
): void {
  if (!fftDb?.length) return;
  if (!state.wfHasData) {
    state.wfHasData = true;
    el('wfEmpty').classList.add('hidden');
  }
  visualizer.pushSpectrum(fftDb, freqs, maxHz);
}

function drawWaveform(peaks: number[] | undefined): void {
  if (peaks?.length) {
    state.lastPeaks = peaks;
    if (!state.oscHasData) {
      state.oscHasData = true;
      el('oscEmpty').classList.add('hidden');
    }
  }
  visualizer.pushWaveform(peaks);
}

function setupResizeObservers(): void {
  if (typeof ResizeObserver === 'undefined') return;
  const canvasObs = new ResizeObserver(() => {
    visualizer.paintWaterfall();
    visualizer.paintWaveform();
  });
  canvasObs.observe(wfCanvas);
  canvasObs.observe(oscCanvas);

  const rollObs = new ResizeObserver(() => {
    pianoRoll.resize();
  });
  rollObs.observe(pianoRollCanvas);

  const pipeObs = new ResizeObserver(() => {
    if (!state.pipelineVizCollapsed) {
      pipelineViz.resize();
      updatePipelineViz();
    }
  });
  pipeObs.observe(pipelineVizCanvas);

  const stemsObs = new ResizeObserver(() => {
    cacheMeterWidths();
  });
  stemsObs.observe(el('stemsList'));
}

function renderFreqRows(items: DominantFreq[]): void {
  const tbody = el('freqRows');
  clearEl(tbody);
  if (!items.length) {
    const tr = document.createElement('tr');
    tr.className = 'freq-empty';
    const td = document.createElement('td');
    td.colSpan = 4;
    td.textContent = 'No dominant peaks detected';
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }
  for (const df of items.slice(0, 5)) {
    const tr = document.createElement('tr');
    const c1 = document.createElement('td');
    c1.textContent = (Number(df.freq_hz) || 0).toFixed(1);
    const c2 = document.createElement('td');
    c2.textContent = df.note_name || '--';
    const c3 = document.createElement('td');
    const ce = Number(df.cents_error) || 0;
    const absCe = Math.abs(ce);
    c3.className = absCe <= 8 ? 'cents-ok' : absCe <= 25 ? 'cents-warn' : 'cents-off';
    c3.textContent = `${ce >= 0 ? '+' : ''}${ce.toFixed(1)}c`;
    const c4 = document.createElement('td');
    c4.className = 'num';
    c4.textContent = Number(df.db_fs).toFixed(1);
    tr.append(c1, c2, c3, c4);
    tbody.appendChild(tr);
  }
}

function applySnapshot(s: AnalysisSnapshot): void {
  state.lastSnapshot = s;
  if (s.waveform_peaks?.length) {
    state.lastWaveformArr = s.waveform_peaks;
  }
  if (s.track_title) {
    const t = el('trackTitle');
    t.textContent = s.track_title;
    t.title = s.track_title;
  }
  if (s.tempo_bpm && s.tempo_bpm > 0) {
    state.bpm = s.tempo_bpm;
    el('bpm').textContent = s.tempo_bpm.toFixed(1);
  }
  el('keyName').textContent = s.key?.name ?? '--';
  if (s.key?.name && s.key.name !== state.activeMeta.key) {
    state.activeMeta.key = s.key.name;
    renderNowPlayingCard();
  }
  el('chordName').textContent = s.chord?.symbol ?? 'N/C';
  if (s.reference_a4_hz && s.reference_a4_hz > 0) {
    state.refA4 = s.reference_a4_hz;
    el('refA4').textContent = s.reference_a4_hz.toFixed(1);
  }
  if (state.liveCtx || state.recActive) return;

  const db = s.db_fs ?? -96;
  el('lvlDb').textContent = `${db.toFixed(1)} dB`;
  el('lvlBar').style.transform = `scaleX(${clamp((db + 60) / 60, 0, 1).toFixed(3)})`;
  drawWaterfall(s.spectrum?.fft_db, s.dominant_freqs, s.spectrum?.max_hz);
  drawWaveform(s.waveform_peaks);
  if (s.decomposition) {
    const d = s.decomposition;
    const presenceChanged = applyStemPresence(undefined, undefined, d.stems);
    if (presenceChanged) updateStemDetectionUi();
    const hp = Math.round((d.harmonic_ratio || 0) * 100);
    const pp = Math.round((d.percussive_ratio || 0) * 100);
    const np = Math.max(0, 100 - hp - pp);
    const ratios = [hp, pp, np];
    document.querySelectorAll('.hpn-legend span').forEach((label, i) => {
      label.setAttribute('title', ratios[i] + '%');
    });
    el('hpnText').textContent = `H ${hp}% · P ${pp}% · N ${np}%`;
    const hpnKey = `${hp}:${pp}:${np}`;
    if (!state.hpnReady) {
      state.hpnReady = true;
      const track = el('hpnH').parentElement;
      if (track) track.style.position = 'relative';
      for (const id of ['hpnH', 'hpnP', 'hpnN']) {
        const seg = el(id);
        seg.style.position = 'absolute';
        seg.style.left = '0';
        seg.style.top = '0';
        seg.style.bottom = '0';
        seg.style.width = '100%';
        seg.style.transformOrigin = 'left center';
        seg.style.willChange = 'transform';
      }
    }
    if (hpnKey !== state.hpnLast) {
      state.hpnLast = hpnKey;
      el('hpnH').style.transform = `translateX(0%) scaleX(${(hp / 100).toFixed(4)})`;
      el('hpnP').style.transform = `translateX(${hp}%) scaleX(${(pp / 100).toFixed(4)})`;
      el('hpnN').style.transform = `translateX(${hp + pp}%) scaleX(${(np / 100).toFixed(4)})`;
    }
    el('flatBadge').textContent = (d.spectral_flatness || 0).toFixed(2);
    const now = performance.now();
    for (const st of d.stems || []) {
      const detected = st.detected !== false && isStemDetected(st.name) !== false;
      const ratio = detected ? clamp(st.energy_ratio || 0, 0, 1) : 0;
      const pctEl = document.getElementById(`stPct-${st.name}`);
      const fillEl = document.getElementById(`stFill-${st.name}`);
      const peakEl = document.getElementById(`stPeak-${st.name}`);
      if (pctEl) {
        if (!detected) {
          pctEl.textContent = 'Not detected';
        } else {
          const dbStr = Number.isFinite(st.db_fs) && st.db_fs > -90 ? ` · ${st.db_fs.toFixed(0)} dB` : '';
          pctEl.textContent = `${Math.round(ratio * 100)}%${dbStr}`;
        }
      }
      if (fillEl) fillEl.style.transform = `scaleX(${ratio.toFixed(3)})`;
      if (peakEl) {
        const prev = state.peakHold.get(st.name);
        const nextVal = !detected
          ? 0
          : !prev || ratio >= prev.val || now - prev.time > 900
            ? ratio
            : prev.val;
        const nextTime = !prev || ratio >= prev.val ? now : prev.time;
        state.peakHold.set(st.name, { val: nextVal, time: nextTime });
        const width = state.meterWidths.get(st.name) ?? 120;
        peakEl.style.transform = `translateX(${Math.round(nextVal * width)}px)`;
      }
    }
  }
  renderFreqRows(s.dominant_freqs ?? []);
  const notes = el('activeNotes');
  clearEl(notes);
  for (const n of (s.active_notes ?? []).filter((x) => x.is_active_now).slice(0, 8)) {
    const chip = document.createElement('span');
    chip.className = 'note-chip';
    chip.textContent = `${n.note_name} ${Math.round(n.freq_hz)} Hz`;
    notes.appendChild(chip);
  }
  syncPlaybackLiveTranscription(getCurrentPlaybackSec(), s);
  updatePipelineViz(s.time_sec ?? getCurrentPlaybackSec());
}

function updateSelectionUi(): void {
  const has = Boolean(
    state.score && state.selIdx >= 0 && state.selIdx < state.score.tab_notes.length,
  );
  for (const id of [
    'edOctDown', 'edSemiDown', 'edSemiUp', 'edOctUp',
    'edStrUp', 'edStrDown', 'edStartMinus', 'edStartPlus',
    'edDurMinus', 'edDurPlus', 'edDel', 'edFret',
  ]) {
    el<HTMLButtonElement | HTMLInputElement>(id).disabled = !has;
  }
  el<HTMLButtonElement>('edUndo').disabled = state.undoStack.length === 0;
  el<HTMLButtonElement>('edRedo').disabled = state.redoStack.length === 0;

  const info = el('selInfo');
  clearEl(info);
  if (!has || !state.score) {
    info.textContent = 'Select a note to inspect or edit';
    return;
  }

  const n = state.score.tab_notes[state.selIdx];
  const name = midiName(n.midi_pitch);
  const hz = midiToHz(n.midi_pitch, state.refA4);
  const startSec = tickToSec(state.score, n.tick);
  const endSec = tickToSec(state.score, n.tick + n.duration_ticks);
  const durSec = Math.max(0, endSec - startSec);
  const dispFret = n.fret - state.capo;

  const primary = document.createElement('span');
  primary.className = 'sel-info-primary';
  primary.textContent = `${name} · MIDI ${n.midi_pitch} · ${hz.toFixed(1)} Hz`;
  info.appendChild(primary);

  const posText = document.createElement('span');
  posText.textContent = ` · S${n.string_number} F${n.fret}`;
  info.appendChild(posText);

  if (state.capo > 0) {
    const capoSpan = document.createElement('span');
    if (dispFret < 0) {
      capoSpan.className = 'sel-info-oob';
      capoSpan.textContent = ` (capo ${dispFret}, below capo)`;
    } else {
      capoSpan.textContent = ` (capo F${dispFret})`;
    }
    info.appendChild(capoSpan);
  }

  const timeSpan = document.createElement('span');
  timeSpan.textContent = ` · ${startSec.toFixed(2)}s · ${durSec.toFixed(2)}s`;
  info.appendChild(timeSpan);

  const bend = summarizeBend(resolveNoteBends(state.score, n));
  if (bend) {
    const bendSpan = document.createElement('span');
    bendSpan.className = 'sel-info-bend';
    const sign = bend.peakCents >= 0 ? '+' : '';
    bendSpan.textContent = ` · bend ${sign}${Math.round(bend.peakCents)}c (${bend.label})`;
    info.appendChild(bendSpan);
  }

  el<HTMLInputElement>('edFret').value = String(n.fret);
}

function buildChordStrip(): void {
  const wrap = el('chordStripWrap');
  const strip = el('chordStrip');
  clearEl(strip);
  state.chordButtons = [];
  state.activeChordIdx = -1;

  const chords = state.score?.chords ?? [];
  if (!chords.length || !state.score) {
    wrap.classList.add('hidden');
    return;
  }

  chords.forEach((ch) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'chord-chip';
    const startSec =
      typeof ch.start_sec === 'number'
        ? ch.start_sec
        : typeof ch.tick === 'number'
          ? tickToSec(state.score!, ch.tick)
          : 0;
    btn.dataset.startSec = String(startSec);
    btn.dataset.endSec = String(typeof ch.end_sec === 'number' ? ch.end_sec : startSec + 1);
    btn.setAttribute('aria-label', `Chord ${ch.symbol} at ${formatTime(startSec)}`);

    const sym = document.createElement('span');
    sym.textContent = ch.symbol || 'N/C';
    const tm = document.createElement('span');
    tm.className = 'chord-chip-time';
    tm.textContent = formatTime(startSec);
    btn.append(sym, tm);

    btn.addEventListener('click', () => {
      seekTo(startSec);
    });
    strip.appendChild(btn);
    state.chordButtons.push(btn);
  });
  wrap.classList.remove('hidden');
  updateActiveChord(getCurrentPlaybackSec());
}

function updateActiveChord(sec: number): void {
  if (!state.chordButtons.length) return;
  let found = -1;
  for (let i = 0; i < state.chordButtons.length; i++) {
    const btn = state.chordButtons[i];
    const s = Number(btn.dataset.startSec) || 0;
    const e = Number(btn.dataset.endSec) || s;
    const nextStart =
      i + 1 < state.chordButtons.length
        ? Number(state.chordButtons[i + 1].dataset.startSec) || e
        : Number.POSITIVE_INFINITY;
    if (sec >= s && sec < Math.max(e, nextStart)) {
      found = i;
      break;
    }
  }
  if (found === state.activeChordIdx) return;
  if (state.activeChordIdx >= 0 && state.chordButtons[state.activeChordIdx]) {
    state.chordButtons[state.activeChordIdx].classList.remove('is-active');
  }
  state.activeChordIdx = found;
  if (found >= 0) {
    const activeBtn = state.chordButtons[found];
    activeBtn.classList.add('is-active');
    const strip = el('chordStrip');
    const left = activeBtn.offsetLeft - strip.clientWidth / 2 + activeBtn.offsetWidth / 2;
    if (Math.abs(strip.scrollLeft - left) > 24 && isAnyPlaybackActive()) {
      strip.scrollTo({ left: Math.max(0, left), behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
    }
  }
}

function selectScoreNote(index: number): void {
  const score = state.score;
  if (!score?.tab_notes[index]) return;
  el<HTMLDetailsElement>('noteTools').open = true;
  state.selIdx = index;
  updateSelectionUi();
  const host = el('vexScore');
  host.querySelectorAll('.is-sel').forEach((item) => item.classList.remove('is-sel'));
  host.querySelectorAll(`[data-notes~="${index}"]`).forEach((item) => item.classList.add('is-sel'));
  seekTo(tickToSec(score, score.tab_notes[index].tick));
}

// Most sessions start with analysis or karaoke. Load engraving only when
// the first playable score opens. A slow import must use the latest song.
let renderScoreView: typeof renderCompactScore | undefined;
let loadingScore = false;

function renderScore(): void {
  if (state.view !== 'score') return;
  const host = el('vexScore');
  const wrap = el('scoreWrap');
  wrap.classList.toggle('hidden', state.scoreView === 'hidden');
  const empty = !state.score?.tab_notes.length;
  el('scorePlayhead').hidden = empty;
  if (!state.score || empty || state.scoreView === 'hidden') {
    el('capoWarn').classList.add('hidden');
    host.replaceChildren();
    if (empty) {
      const message = document.createElement('p');
      message.className = 'score-empty';
      message.textContent = state.durationSec
        ? 'No playable notes in this score. Try a different instrument or note transcriber in settings.'
        : 'Load a recording to see its score and tablature.';
      host.append(message);
    }
    return;
  }
  if (!renderScoreView) {
    el('scorePlayhead').hidden = true;
    host.textContent = 'Preparing sheet music…';
    if (!loadingScore) {
      loadingScore = true;
      void import('#score').then(
        module => { renderScoreView = module.renderScoreView; },
        () => { renderScoreView = renderCompactScore; },
      ).then(() => {
        loadingScore = false;
        renderScore();
      });
    }
    return;
  }
  state.metrics = renderScoreView(
    host,
    state.score,
    state.scoreView,
    state.selIdx,
    state.capo,
    selectScoreNote,
  );
  const capoWarn = el('capoWarn');
  if (state.capo > 0 && state.metrics.outOfRangeCount > 0) {
    const count = state.metrics.outOfRangeCount;
    capoWarn.textContent = `${count} below capo`;
    capoWarn.classList.remove('hidden');
  } else {
    capoWarn.classList.add('hidden');
  }
  updatePlayhead(getCurrentPlaybackSec());
}

function syncPlaybackLiveTranscription(sec: number, snap?: AnalysisSnapshot): void {
  if (state.liveCtx || state.recActive || !state.liveTranscribeOn) return;
  const playing = isAnyPlaybackActive();

  // Detect backward seek and reset playback note history cleanly.
  if (state.playbackPrevSec >= 0 && sec + 0.35 < state.playbackPrevSec) {
    liveTracker.reset(0);
    state.playbackLastNoteKey = '';
    renderLiveTranscriptStrip();
  }
  state.playbackPrevSec = sec;

  if (!playing) {
    if (liveTracker.endActiveNote()) renderLiveTranscriptStrip();
    pianoRoll.setLiveMidi(null);
    return;
  }

  const activeItems: Array<{
    midi: number;
    name: string;
    hz: number;
    cents: number;
    instrument: string;
    startSec: number;
    velocity: number;
  }> = [];

  const mode = state.rollMode;
  const scoreNotes: ScoreNoteEvent[] = state.score?.notes ?? [];
  if (scoreNotes.length > 0) {
    let candidates = scoreNotes;
    if (mode !== 'all') {
      const exact = scoreNotes.filter((n) => {
        const inst = normalizeInstrumentKey(n.instrument);
        if (mode === 'guitar' || mode === 'dropd') {
          return inst === 'guitar' || inst === 'dropd';
        }
        return inst === mode;
      });
      if (exact.length > 0) candidates = exact;
    }
    for (const n of candidates) {
      if (sec >= n.start_sec && sec <= n.end_sec) {
        const midi = clamp(Math.round(n.midi_pitch), 21, 108);
        const rawVel = Number(n.velocity);
        const velocity =
          Number.isFinite(rawVel) && rawVel > 1
            ? rawVel / 127
            : Number.isFinite(rawVel)
              ? rawVel
              : 0.8;
        activeItems.push({
          midi,
          name: n.note_name?.trim() || midiName(midi),
          hz: midiToHz(midi, state.refA4),
          cents: 0,
          instrument: normalizeInstrumentKey(n.instrument) || (mode !== 'all' ? mode : el<HTMLSelectElement>('selInstrument').value),
          startSec: n.start_sec,
          velocity,
        });
      }
    }
  } else if (state.score?.tab_notes?.length) {
    for (const tn of state.score.tab_notes) {
      const t0 = tickToSec(state.score, tn.tick);
      const t1 = Math.max(t0 + 0.08, tickToSec(state.score, tn.tick + tn.duration_ticks));
      if (sec >= t0 && sec <= t1) {
        const midi = clamp(Math.round(tn.midi_pitch), 21, 108);
        activeItems.push({
          midi,
          name: midiName(midi),
          hz: midiToHz(midi, state.refA4),
          cents: 0,
          instrument: el<HTMLSelectElement>('selInstrument').value || 'guitar',
          startSec: t0,
          velocity: tn.velocity || 0.8,
        });
      }
    }
  }

  if (!activeItems.length && snap?.active_notes?.length) {
    for (const an of snap.active_notes.filter((x) => x.is_active_now)) {
      const midi = clamp(Math.round(an.midi_pitch), 21, 108);
      activeItems.push({
        midi,
        name: an.note_name || midiName(midi),
        hz: an.freq_hz || midiToHz(midi, state.refA4),
        cents: 0,
        instrument: mode !== 'all' ? mode : el<HTMLSelectElement>('selInstrument').value || 'guitar',
        startSec: sec,
        velocity: 0.8,
      });
    }
  }

  if (!activeItems.length) {
    if (liveTracker.endActiveNote()) renderLiveTranscriptStrip();
    pianoRoll.setLiveMidi(null);
    el('livePitchNote').textContent = '--';
    el('livePitchNote').classList.add('is-idle');
    el('liveCentsNeedle').classList.add('hidden');
    el('liveStatusMeta').textContent = state.rollPlaying ? 'Roll Playback' : 'Track Playback';
    state.playbackLastNoteKey = '';
    return;
  }

  // Enrich cents error from dominant spectrum peaks if available.
  const domFreqs = snap?.dominant_freqs ?? state.lastSnapshot?.dominant_freqs ?? [];
  if (domFreqs.length > 0) {
    for (const item of activeItems) {
      const match = domFreqs.find((df) => Math.round(df.nearest_midi) === item.midi);
      if (match && Number.isFinite(match.cents_error)) {
        item.cents = match.cents_error;
      }
    }
  }

  // Pick the most prominent note (most recent onset, then highest velocity, then top pitch).
  activeItems.sort((a, b) => b.startSec - a.startSec || b.velocity - a.velocity || b.midi - a.midi);
  const primary = activeItems[0];
  const posInst =
    primary.instrument === 'guitar' ||
    primary.instrument === 'dropd' ||
    primary.instrument === 'bass' ||
    primary.instrument === 'ukulele' ||
    primary.instrument === 'vocals'
      ? primary.instrument
      : el<HTMLSelectElement>('selInstrument').value || 'guitar';

  const pitch: LivePitchInfo = {
    hz: primary.hz,
    midi: primary.midi,
    name: primary.name,
    cents: primary.cents,
    confidence: 1,
    rms: 0.25,
    position: mapPitchToPosition(primary.midi, posInst, state.capo),
  };

  pianoRoll.setLiveMidi(primary.midi);
  el('liveStatusMeta').textContent = state.rollPlaying ? 'Roll Playback' : 'Track Playback';

  const noteEl = el('livePitchNote');
  const metaEl = el('livePitchMeta');
  const needleEl = el('liveCentsNeedle');
  noteEl.textContent = pitch.name;
  noteEl.classList.remove('is-idle');

  const instLabel = primary.instrument
    ? primary.instrument[0].toUpperCase() + primary.instrument.slice(1)
    : '';
  const posText =
    primary.instrument === 'piano'
      ? 'Piano'
      : primary.instrument === 'vocals'
        ? 'Vocal'
        : formatPositionLabel(pitch.position, posInst, state.capo);
  const extraLabel = instLabel && !posText.toLowerCase().includes(instLabel.toLowerCase()) ? ` · ${instLabel}` : '';
  const centsSign = pitch.cents >= 0 ? '+' : '';
  metaEl.textContent = `${pitch.hz.toFixed(1)} Hz · ${centsSign}${pitch.cents.toFixed(1)}c · ${posText}${extraLabel}`;

  const needlePct = clamp(50 + pitch.cents, 2, 98);
  needleEl.style.left = `${needlePct.toFixed(1)}%`;
  needleEl.classList.remove('hidden', 'is-warn', 'is-off');
  const absC = Math.abs(pitch.cents);
  if (absC > 25) needleEl.classList.add('is-off');
  else if (absC > 8) needleEl.classList.add('is-warn');

  const activeNotesEl = el('activeNotes');
  clearEl(activeNotesEl);
  const seenMidi = new Set<number>();
  for (const item of activeItems) {
    if (seenMidi.has(item.midi)) continue;
    seenMidi.add(item.midi);
    const chip = document.createElement('span');
    chip.className = 'note-chip';
    chip.textContent = `${item.name} ${Math.round(item.hz)} Hz`;
    activeNotesEl.appendChild(chip);
    if (seenMidi.size >= 8) break;
  }

  const onsetKey = `${primary.midi}@${primary.startSec.toFixed(2)}`;
  const tMs = Math.max(0, sec * 1000);
  if (onsetKey !== state.playbackLastNoteKey) {
    state.playbackLastNoteKey = onsetKey;
    // Commit onset immediately into the live transcript tracker using song-clock time.
    liveTracker.push(pitch, tMs);
    liveTracker.push(pitch, tMs);
    renderLiveTranscriptStrip();
  } else {
    liveTracker.push(pitch, tMs);
    const nowMs = performance.now();
    if (nowMs - state.playbackLastScrollMs > 180) {
      state.playbackLastScrollMs = nowMs;
      renderLiveTranscriptStrip();
    }
  }
}

function updatePlayhead(sec: number): void {
  const isPlaying = isAnyPlaybackActive();
  if (state.view === 'keys') pianoRoll.setTime(sec, isPlaying);
  updateActiveChord(sec);
  updateActiveLyric(sec);
  syncPlaybackLiveTranscription(sec);
  updatePipelineViz(sec, isPlaying);
  if (loadingScore || state.view !== 'score' || !state.score?.tab_notes.length ||
      state.scoreView === 'hidden') return;
  const x = scorePosition(state.metrics, playbackTick(state.score, sec));
  el('scorePlayhead').style.transform = `translateX(${Math.round(x)}px)`;
  const wrap = el('scoreWrap');
  const visLeft = wrap.scrollLeft;
  const visRight = visLeft + wrap.clientWidth;
  if (x < visLeft + 40 || x > visRight - 80) {
    wrap.scrollLeft = Math.max(0, x - Math.round(wrap.clientWidth * 0.25));
  }
}

function setDirty(dirty: boolean, saved = false): void {
  state.dirty = dirty;
  const badge = el('saveBadge');
  if (dirty) {
    badge.textContent = 'Unsaved';
    badge.className = 'save-badge';
  } else if (saved) {
    badge.textContent = 'Saved';
    badge.className = 'save-badge ok';
  } else {
    badge.className = 'save-badge hidden';
  }
}

function pushUndo(): void {
  if (!state.score) return;
  state.undoStack.push(cloneTabs(state.score.tab_notes));
  if (state.undoStack.length > 100) state.undoStack.shift();
  state.redoStack = [];
}

function syncScoreViews(): void {
  pianoRoll.setScore(state.score);
  setDirty(true);
  updateSelectionUi();
  renderScore();
}

function nudgePitch(delta: number): void {
  if (!state.score || state.selIdx < 0) return;
  const n = state.score.tab_notes[state.selIdx];
  const open = state.score.open_midi[n.string_number - 1];
  const nextFret = clamp(n.fret + delta, 0, state.score.max_fret);
  if (nextFret === n.fret) return;
  pushUndo();
  n.fret = nextFret;
  n.midi_pitch = open + nextFret;
  syncScoreViews();
}

function stepNote(dir: -1 | 1): void {
  if (!state.score || !state.score.tab_notes.length) return;
  const order = state.score.tab_notes
    .map((note, idx) => ({ note, idx }))
    .sort((a, b) => a.note.tick - b.note.tick || a.note.string_number - b.note.string_number);
  const curPos = order.findIndex((o) => o.idx === state.selIdx);
  const nextPos =
    curPos < 0 ? (dir > 0 ? 0 : order.length - 1) : clamp(curPos + dir, 0, order.length - 1);
  const nextIdx = order[nextPos].idx;
  if (nextIdx === state.selIdx) return;
  selectScoreNote(nextIdx);
}

function shiftString(dir: number): void {
  if (!state.score || state.selIdx < 0) return;
  const n = state.score.tab_notes[state.selIdx];
  const nextS = n.string_number + dir;
  if (nextS < 1 || nextS > state.score.open_midi.length) return;
  const nextFret = n.midi_pitch - state.score.open_midi[nextS - 1];
  if (nextFret < 0 || nextFret > state.score.max_fret) {
    setNotice(`Cannot move ${midiName(n.midi_pitch)} to string ${nextS}.`, 'warn');
    return;
  }
  pushUndo();
  n.string_number = nextS;
  n.fret = nextFret;
  syncScoreViews();
}

function seekTo(sec: number): void {
  const clamped = state.durationSec > 0 ? clamp(sec, 0, state.durationSec) : Math.max(0, sec);
  try {
    audioEl.currentTime = clamped;
  } catch {
    // Ignore before metadata loads.
  }
  state.rollLastSec = clamped;
  el('timeCur').textContent = formatTime(clamped);
  if (state.durationSec > 0) {
    const frac = clamp(clamped / state.durationSec, 0, 1);
    el<HTMLInputElement>('scrubber').value = String(Math.round(frac * 1000));
    el('scrubFill').style.transform = `scaleX(${frac.toFixed(4)})`;
  }
  resyncSynthIfPlaying(clamped);
  if (state.stem !== 'mix' && state.studioMixer) state.studioMixer.sync();
  updatePlayhead(clamped);
  void fetchSnapshot(clamped);
  if (!audioEl.paused && !audioEl.ended) startTransport();
}

const VOL_STORAGE_KEY = 'overtone.masterVolume';
const MUTE_STORAGE_KEY = 'overtone.masterMuted';

function loadMasterAudioPrefs(): void {
  try {
    const savedVol = localStorage.getItem(VOL_STORAGE_KEY);
    if (savedVol !== null) {
      const parsed = parseFloat(savedVol);
      if (Number.isFinite(parsed)) state.masterVolume = clamp(parsed, 0, 1);
    }
    const savedMute = localStorage.getItem(MUTE_STORAGE_KEY);
    if (savedMute !== null) state.masterMuted = savedMute === 'true';
  } catch {
    // Private browsing or blocked storage.
  }
}

function saveMasterAudioPrefs(): void {
  try {
    localStorage.setItem(VOL_STORAGE_KEY, String(state.masterVolume));
    localStorage.setItem(MUTE_STORAGE_KEY, String(state.masterMuted));
  } catch {
    // Session-only fallback.
  }
}

function effectiveMasterVolume(): number {
  return state.masterMuted ? 0 : clamp(state.masterVolume, 0, 1);
}

function updateVolumeUi(): void {
  const eff = effectiveMasterVolume();
  const pct = Math.round(eff * 100);
  const slider = document.getElementById('volSlider') as HTMLInputElement | null;
  const readout = document.getElementById('volReadout');
  const btnMute = document.getElementById('btnMute') as HTMLButtonElement | null;
  if (slider) {
    slider.value = String(pct);
    slider.style.setProperty('--vol-pct', `${pct}%`);
  }
  if (readout) readout.textContent = `${pct}%`;
  if (btnMute) {
    const muted = state.masterMuted || state.masterVolume <= 0;
    btnMute.dataset.level = muted ? 'muted' : eff < 0.5 ? 'low' : 'high';
    btnMute.setAttribute('aria-pressed', String(muted));
    btnMute.setAttribute('aria-label', muted ? 'Unmute audio' : 'Mute audio');
    btnMute.title = muted ? 'Unmute audio (M)' : 'Mute audio (M)';
  }
}

function applyMasterVolume(): void {
  const eff = effectiveMasterVolume();
  const mode = state.playbackMode;
  const modeScale = mode === 'simulated' ? 0 : mode === 'blend' ? 0.6 : 1;
  audioEl.volume = clamp(modeScale * eff, 0, 1);
  recPreviewAudio.volume = eff;
  synthEngine.setMasterVolume(eff);
  StemMixer.setGlobalMasterVolume(eff);
  state.studioMixer?.setMasterVolume(eff);
  updateVolumeUi();
}

function toggleMasterMute(): void {
  if (state.masterMuted || state.masterVolume <= 0) {
    state.masterMuted = false;
    if (state.masterVolume <= 0) state.masterVolume = 0.8;
  } else {
    state.masterMuted = true;
  }
  saveMasterAudioPrefs();
  applyMasterVolume();
}

function closeStudioMixer(): void {
  if (!state.studioMixer) return;
  state.studioMixer.close();
  state.studioMixer = null;
  state.studioMixerRev = -1;
  audioEl.muted = false;
}

function getOrCreateStudioMixer(): StemMixer | null {
  if (state.studioMixerFailedRev === state.sessionRev) return null;
  if (state.studioMixer && state.studioMixerRev === state.sessionRev) {
    return state.studioMixer;
  }
  closeStudioMixer();
  try {
    const ctx = new AudioContext();
    const rev = state.sessionRev;
    const mixer = new StemMixer(
      ctx,
      audioEl,
      rev,
      () => {},
      () => {
        if (state.studioMixer !== mixer) return;
        const failedStem = state.stem;
        state.studioMixerFailedRev = rev;
        closeStudioMixer();
        if (failedStem !== 'mix' && state.sessionRev === rev) {
          switchStem(failedStem);
        }
      },
    );
    mixer.setMasterVolume(effectiveMasterVolume());
    state.studioMixer = mixer;
    state.studioMixerRev = rev;
    return mixer;
  } catch {
    state.studioMixerFailedRev = state.sessionRev;
    return null;
  }
}

function switchStem(stem: string): void {
  if (!state.durationSec) return;
  const prevTime = audioEl.paused ? getCurrentPlaybackSec() : audioEl.currentTime;
  const wasPlaying = isAnyPlaybackActive();
  // Audition is always the isolated recording, never a hidden synth layer.
  if (state.rollPlaying) stopRollPlay();
  if (state.editedPlaying) stopEdited();
  if (state.playbackMode !== 'original') {
    document.querySelector<HTMLButtonElement>('[data-pbmode="original"]')?.click();
  }
  state.stem = stem;
  el('fullMix').setAttribute('aria-pressed', String(stem === 'mix'));
  document.querySelectorAll('#stemSwitcher button').forEach((b) => {
    b.classList.toggle('is-active', (b as HTMLButtonElement).dataset.stem === stem);
  });
  for (const name of ALL_STEM_NAMES) {
    document.getElementById(`stBtn-${name}`)?.classList.toggle('is-active', name === stem);
  }
  const mixUrl = `/api/audio?stem=mix&g=${state.sessionRev}`;
  const currentSrc = audioEl.getAttribute('src') || '';
  if (stem === 'mix') {
    state.studioMixer?.stop();
    audioEl.muted = false;
    if (currentSrc === mixUrl && audioEl.readyState >= 1) {
      audioEl.playbackRate = parseFloat(el<HTMLSelectElement>('selSpeed').value) || 1;
      if (wasPlaying && audioEl.paused) {
        void audioEl.play().catch(err => {
          if (err.name !== 'AbortError') setNotice('Could not play Full mix.', 'warn');
        });
      }
      if (wasPlaying) startTransport();
      return;
    }
  } else if (state.view !== 'karaoke' && currentSrc === mixUrl) {
    const mixer = getOrCreateStudioMixer();
    if (mixer) {
      for (const name of state.availableStems) {
        if (name !== 'mix') mixer.setVolume(name, name === stem ? 1 : 0);
      }
      audioEl.muted = true;
      audioEl.playbackRate = parseFloat(el<HTMLSelectElement>('selSpeed').value) || 1;
      if (wasPlaying && audioEl.paused) {
        void audioEl.play().catch(err => {
          if (err.name !== 'AbortError') setNotice('Could not play that part. Try Full mix.', 'warn');
        });
      }
      mixer.sync();
      if (wasPlaying) startTransport();
      return;
    }
  }
  closeStudioMixer();
  audioEl.src = `/api/audio?stem=${encodeURIComponent(stem)}&g=${state.sessionRev}`;
  audioEl.load();
  // Before metadata arrives currentTime sets the default start position.
  // Rapid switches no longer leave callbacks that seek or start a later song.
  audioEl.currentTime = Number.isFinite(prevTime) ? prevTime : 0;
  audioEl.playbackRate = parseFloat(el<HTMLSelectElement>('selSpeed').value) || 1;
  if (wasPlaying) {
    void audioEl.play().catch(err => {
      if (err.name !== 'AbortError') setNotice('Could not play that part. Try Full mix.', 'warn');
    });
  }
}

async function fetchSnapshot(sec: number): Promise<void> {
  const now = performance.now();
  if (state.snapInFlight || now - state.lastSnapFetch < 80) return;
  const rev = state.sessionRev;
  state.snapInFlight = true;
  state.lastSnapFetch = now;
  try {
    const res = await apiFetch<AnalysisSnapshot>(`/api/snapshot?t=${Math.max(0, sec).toFixed(3)}`);
    if (res.ok && res.data && rev === state.sessionRev) applySnapshot(res.data);
  } finally {
    state.snapInFlight = false;
  }
}

async function fetchScore(): Promise<void> {
  const rev = state.sessionRev;
  const res = await apiFetch<ScoreData>('/api/score');
  if (rev !== state.sessionRev) return;
  if (!res.ok || !res.data) {
    setNotice(res.error || 'Could not load score.', 'warn');
    return;
  }
  state.score = res.data;
  if (res.data.pipeline_info) {
    state.pipelineInfo = res.data.pipeline_info;
    updatePipelineVizMeta();
  }
  if (res.data.separator_name) state.separatorName = res.data.separator_name;
  if (res.data.transcriber_name) state.transcriberName = res.data.transcriber_name;
  applyStemPresence(res.data.stem_presence, res.data.detected_stems);
  updateStemDetectionUi();
  pianoRoll.setScore(state.score);
  if (res.data.key?.name) {
    state.activeMeta.key = res.data.key.name;
    renderNowPlayingCard();
  }
  state.selIdx = -1;
  state.undoStack = [];
  state.redoStack = [];
  setDirty(false);
  el('scoreTitle').textContent = res.data.tuning_name || 'Score & tab';
  const fb = el('fallbackBadge');
  if (res.data.fallback_note?.trim()) {
    fb.textContent = res.data.fallback_note.trim();
    fb.classList.remove('hidden');
  } else {
    fb.classList.add('hidden');
  }
  buildChordStrip();
  if (Array.isArray(res.data.vocal_phrases)) {
    state.vocalPhrases = res.data.vocal_phrases.filter(
      (p) =>
        Number.isFinite(p?.start_sec) &&
        Number.isFinite(p?.end_sec) &&
        p.end_sec > p.start_sec,
    );
    updateVocalPhraseCount();
    if (!state.lyricLines.length) renderLyricsList();
  }
  updateSelectionUi();
  renderScore();
  updatePipelineViz();
}

async function applyStatus(st: ServerStatus): Promise<void> {
  const changed = st.session_rev !== state.sessionRev;
  if (changed) {
    cancelLyrics();
    el<HTMLDetailsElement>('noteTools').open = false;
    el<HTMLInputElement>('lookupTitle').value = '';
    el<HTMLInputElement>('lookupArtist').value = '';
    state.captionStemUserChosen = false;
    state.rollArrangeMode = false;
    window.clearTimeout(state.lyricsSaveTimer);
    state.lyricsDirtySave = false;
    stopLiveCaptions();
    setLyricsEditorOpen(false);
    state.lyricLines = [];
    state.vocalPhrases = [];
    renderLyricsList();
    if (state.sessionRev !== -1) clearSourceCard();
    trackWave.setPeaks([]);
    el('scrubFill').style.transform = 'scaleX(0)';
    el<HTMLInputElement>('scrubber').value = '0';
    el('timeCur').textContent = formatTime(0);
  }
  state.spotifyUrl = st.spotify_url || '';
  state.captionEngineAvailable = !!st.caption_engine;
  state.captionEnglishOnly = !!st.caption_english_only;
  if (typeof st.ffmpeg_available === 'boolean') {
    state.useBrowserDecoder = !st.ffmpeg_available;
  }
  el('openReference').classList.toggle('hidden', !state.spotifyUrl);
  state.sessionRev = st.session_rev;
  state.activeTrackId = st.active_track_id ?? state.activeTrackId;
  state.durationSec = st.duration_sec;
  document.body.classList.toggle('has-track', st.duration_sec > 0);
  refreshCaptionControls();
  state.bpm = st.bpm;
  state.sampleRate = st.sample_rate || 44100;
  state.separatorName = st.separator || state.separatorName;
  state.transcriberName = st.transcriber || state.transcriberName;
  state.pipelineInfo = st.pipeline_info ?? null;
  state.activeMeta = {
    title: st.track_title ?? '',
    artist: st.artist ?? '',
    album: (st as UrlMetadataResult).album ?? (changed ? '' : state.activeMeta.album),
    thumbnailUrl: st.thumbnail_url ?? '',
    sourceUrl: st.source_url ?? '',
    provider: st.provider ?? '',
    key: changed ? '' : state.activeMeta.key,
  };
  if (state.spotifyUrl && state.spotifyMeta?.official_url === state.spotifyUrl) {
    if (!state.activeMeta.artist && (state.spotifyMeta.artist || state.spotifyMeta.author_name)) {
      state.activeMeta.artist = (state.spotifyMeta.artist || state.spotifyMeta.author_name || '').trim();
    }
    if (!state.activeMeta.album && state.spotifyMeta.album) {
      state.activeMeta.album = state.spotifyMeta.album.trim();
    }
    if (!state.activeMeta.thumbnailUrl && state.spotifyMeta.thumbnail_url) {
      state.activeMeta.thumbnailUrl = state.spotifyMeta.thumbnail_url;
    }
  }
  renderNowPlayingCard();
  const titleEl = el('trackTitle');
  titleEl.textContent = st.track_title || 'Choose a track';
  titleEl.title = st.track_title;
  el('timeTot').textContent = formatTime(st.duration_sec);
  el('bpm').textContent = st.bpm.toFixed(1);
  updateToolStatus(st);
  const instSel = el<HTMLSelectElement>('selInstrument');
  const instOpt = instSel.querySelector(`option[value="${st.instrument}"]`) as HTMLOptionElement | null;
  if (instOpt && !instOpt.disabled) instSel.value = st.instrument;
  const sepSel = el<HTMLSelectElement>('selSeparator');
  const sepOpt = sepSel.querySelector(`option[value="${st.separator}"]`) as HTMLOptionElement | null;
  if (sepOpt && !sepOpt.disabled) sepSel.value = st.separator;
  const trSel = el<HTMLSelectElement>('selTranscriber');
  const trOpt = trSel.querySelector(`option[value="${st.transcriber}"]`) as HTMLOptionElement | null;
  if (trOpt && !trOpt.disabled) trSel.value = st.transcriber;
  liveTracker.recomputePositions(instSel.value || 'guitar', state.capo);
  renderLiveTranscriptStrip();
  el('statusFoot').textContent = [(st.sample_rate / 1000) + ' kHz',
    st.channels === 1 ? 'Mono' : 'Stereo', formatTime(st.duration_sec)].join('  ·  ');
  if (changed) {
    // Purge all prior track/demo playback, visuals, loops, and live logs.
    closeStudioMixer();
    synthEngine.stop();
    stopRollPlay();
    stopEdited();
    audioEl.pause();
    state.loopA = null;
    state.loopB = null;
    state.loopOn = false;
    state.undoStack = [];
    state.redoStack = [];
    state.selIdx = -1;
    state.peakHold.clear();
    state.stemPresence = {};
    state.lastSnapshot = null;
    state.lastWaveformArr = null;
    state.playbackLastNoteKey = '';
    state.playbackPrevSec = -1;
    state.rollLastSec = 0;
    liveTracker.reset(0);
    renderLiveReadout(null);
    renderLiveTranscriptStrip();
    setPianoRollNote('');
    pipelineViz.clear();
    updateLoop();
    state.availableStems = st.stems?.length
      ? st.stems.slice()
      : ['mix', 'vocals', 'bass', 'drums', 'other'];
    syncKaraoke();
    applyStemPresence(st.stem_presence, st.detected_stems);
    if (!state.availableStems.includes(state.stem) || isStemDetected(state.stem) === false) state.stem = 'mix';
    buildStemList();
    cacheMeterWidths();
    el('wfEmpty').classList.remove('hidden');
    el('oscEmpty').classList.remove('hidden');
    clearWaterfall();
    if (st.duration_sec > 0) {
      audioEl.src = `/api/audio?stem=${encodeURIComponent(state.stem)}&g=${state.sessionRev}`;
    } else {
      audioEl.removeAttribute('src');
      state.score = null;
      pianoRoll.setScore(null);
    }
    audioEl.load();
    state.lastSnapFetch = -Infinity;
    void apiFetch<{ session_rev: number; peaks: number[] }>('/api/waveform')
      .then(({ data }) => {
        if (data?.session_rev === state.sessionRev && data.peaks) trackWave.setPeaks(data.peaks);
      })
      .catch(() => trackWave.setPeaks([]));
    await Promise.all([fetchScore(), fetchSnapshot(0), fetchLyrics()]);
    if (st.session_rev === state.sessionRev) {
      refreshCaptionControls();
      updateLyricsPlaceholder();
      setCapStatus(state.lyricLines.length ? 'Saved' : 'Ready');
    }
    updatePipelineVizMeta();
    updatePipelineViz(0, false);
  } else {
    if (applyStemPresence(st.stem_presence, st.detected_stems)) {
      updateStemDetectionUi();
    }
    updatePipelineVizMeta();
    updatePipelineViz();
  }
}

async function saveScore(resolveTab: boolean): Promise<void> {
  if (!state.score) return;
  const res = await apiFetch<ScoreData>('/api/notes', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      resolve_tab: resolveTab,
      tab_notes: cloneTabs(state.score.tab_notes),
    }),
  });
  if (!res.ok || !res.data) {
    setNotice(res.error || `Save failed (HTTP ${res.status}).`, 'err');
    return;
  }
  state.score = res.data;
  pianoRoll.setScore(state.score);
  setDirty(false, true);
  buildChordStrip();
  updateSelectionUi();
  renderScore();
  setNotice(resolveTab ? 'Auto-fret voicing saved.' : 'Changes saved.', 'ok');
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function updateMonitorUi(): void {
  const btn = el<HTMLButtonElement>('btnMonitor');
  const active = Boolean(state.liveCtx || state.recCtx);
  btn.classList.toggle('hidden', !active);
  if (!active) {
    state.monitorOn = false;
  }
  btn.classList.toggle('is-active', state.monitorOn);
  btn.setAttribute('aria-pressed', state.monitorOn ? 'true' : 'false');
  btn.textContent = state.monitorOn ? 'Hear Audio: On' : 'Hear Audio';
  const mode = state.liveMode ?? state.recSource;
  btn.title =
    mode === 'tab'
      ? 'Route captured tab audio to speakers (off by default because tab audio plays natively; enable only if tab playback is muted)'
      : 'Monitor microphone through speakers (use headphones to avoid speaker feedback)';
}

function updateModeBadge(
  mode: 'mic' | 'tab' | null,
  muted: boolean,
  silent: boolean,
  recording: boolean,
): void {
  const badge = el('modeBadge');
  const liveMeta = el('liveStatusMeta');
  const key = `${mode ?? 'none'}|${muted ? 1 : 0}|${silent ? 1 : 0}|${recording ? 1 : 0}|${state.monitorOn ? 1 : 0}`;
  if (key === state.lastModeBadgeKey) return;
  state.lastModeBadgeKey = key;
  el('liveInput').classList.toggle('is-active', !!mode);

  badge.classList.remove('is-ok', 'is-warn', 'is-rec');
  if (!mode) {
    badge.textContent = 'Track';
    badge.title = 'Analyzing loaded track playback';
    liveMeta.textContent = state.liveTranscribeOn ? 'Idle' : 'Paused';
    return;
  }
  const srcLabel = mode === 'mic' ? 'Live Mic' : 'Tab Audio';
  let statusWord = 'Active';
  let cls: 'is-ok' | 'is-warn' | 'is-rec' = recording ? 'is-rec' : 'is-ok';
  if (muted) {
    statusWord = 'Muted';
    cls = 'is-warn';
  } else if (silent) {
    statusWord = 'Silent';
    cls = 'is-warn';
  }
  const prefix = recording ? `Rec ${mode === 'mic' ? 'Mic' : 'Tab'}` : srcLabel;
  const monTag = state.monitorOn ? ' · Mon' : '';
  badge.textContent = `${prefix} · ${statusWord}${monTag}`;
  badge.classList.add(cls);
  badge.title =
    muted
      ? `${srcLabel} track is muted by the browser or source.`
      : silent
        ? `${srcLabel} is connected but currently quiet or silent.`
        : `${srcLabel} is receiving live audio${state.monitorOn ? ' (speaker monitor on)' : ''}.`;

  if (!state.liveTranscribeOn) {
    liveMeta.textContent = `${prefix} · Transcribe off`;
  } else {
    liveMeta.textContent = `${prefix} · ${statusWord}`;
  }
}

function renderLiveReadout(pitch: LivePitchInfo | null): void {
  const noteEl = el('livePitchNote');
  const metaEl = el('livePitchMeta');
  const needleEl = el('liveCentsNeedle');
  const activeNotesEl = el('activeNotes');

  if (!state.liveTranscribeOn) {
    noteEl.textContent = '--';
    noteEl.classList.add('is-idle');
    metaEl.textContent = 'Live transcription paused — toggle Live Transcribe to resume';
    needleEl.classList.add('hidden');
    return;
  }

  if (!pitch) {
    noteEl.textContent = '--';
    noteEl.classList.add('is-idle');
    if (state.liveCtx || state.recActive) {
      const src = state.liveMode ?? state.recSource;
      metaEl.textContent =
        src === 'tab'
          ? 'Listening to tab audio… waiting for a steady pitched note'
          : 'Listening to mic… play a note or sing steadily';
    } else {
      metaEl.textContent = 'Start Live Mic, Tab Audio, or Record to detect pitch in real time';
    }
    needleEl.classList.add('hidden');
    if (state.liveCtx || state.recActive) clearEl(activeNotesEl);
    return;
  }

  const inst = el<HTMLSelectElement>('selInstrument').value;
  const posText = formatPositionLabel(pitch.position, inst, state.capo);
  const centsSign = pitch.cents >= 0 ? '+' : '';
  const centsAbs = Math.abs(pitch.cents);

  noteEl.textContent = pitch.name;
  noteEl.classList.remove('is-idle');
  metaEl.textContent = `${pitch.hz.toFixed(1)} Hz · ${centsSign}${pitch.cents.toFixed(1)}c · ${posText}`;

  const needlePct = clamp(50 + pitch.cents, 2, 98);
  needleEl.style.left = `${needlePct.toFixed(1)}%`;
  needleEl.classList.remove('hidden', 'is-warn', 'is-off');
  if (centsAbs > 25) needleEl.classList.add('is-off');
  else if (centsAbs > 8) needleEl.classList.add('is-warn');

  clearEl(activeNotesEl);
  const chip = document.createElement('span');
  chip.className = 'note-chip';
  chip.textContent = `${pitch.name} ${Math.round(pitch.hz)} Hz`;
  activeNotesEl.appendChild(chip);
}

function renderLiveTranscriptStrip(): void {
  const strip = el('liveTranscriptStrip');
  const events = liveTracker.getEvents();
  clearEl(strip);

  if (!events.length) {
    const empty = document.createElement('span');
    empty.id = 'liveStripEmpty';
    empty.className = 'live-strip-empty';
    empty.textContent = 'Detected notes appear here in real time (latest 40)';
    strip.appendChild(empty);
    return;
  }

  const inst = el<HTMLSelectElement>('selInstrument').value;
  for (const ev of events) {
    const chip = document.createElement('span');
    chip.className = ev.active ? 'live-note-chip is-active' : 'live-note-chip';
    chip.title = `${ev.name} · ${ev.hz.toFixed(1)} Hz · ${formatPositionLabel(ev.position, inst, state.capo)} · ${ev.durationSec.toFixed(2)}s`;

    const nameSpan = document.createElement('strong');
    nameSpan.textContent = ev.name;

    const subSpan = document.createElement('span');
    subSpan.className = 'live-note-chip-sub';
    const posShort = formatPositionShort(ev.position, inst);
    subSpan.textContent = `${posShort} · ${ev.durationSec.toFixed(1)}s`;

    chip.append(nameSpan, subSpan);
    strip.appendChild(chip);
  }
  strip.scrollTop = strip.scrollHeight;
}

function clearLiveTranscript(): void {
  liveTracker.reset();
  renderLiveReadout(null);
  renderLiveTranscriptStrip();
  if (state.liveCtx || state.recActive) {
    clearEl(el('activeNotes'));
  }
}

async function acquireCaptureStream(mode: 'mic' | 'tab'): Promise<MediaStream | null> {
  if (!navigator.mediaDevices) {
    setNotice('Media capture API is unavailable in this browser context.', 'err');
    return null;
  }
  try {
    let stream: MediaStream;
    if (mode === 'mic') {
      if (typeof navigator.mediaDevices.getUserMedia !== 'function') {
        setNotice('Microphone capture is not supported in this browser.', 'err');
        return null;
      }
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false,
          },
        });
      } catch (err) {
        const name = (err as DOMException)?.name;
        if (name === 'NotAllowedError' || name === 'AbortError') throw err;
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      }
    } else {
      if (typeof navigator.mediaDevices.getDisplayMedia !== 'function') {
        setNotice('Tab audio capture is not supported in this browser.', 'err');
        return null;
      }
      try {
        stream = await navigator.mediaDevices.getDisplayMedia({
          video: true,
          audio: {
            suppressLocalAudioPlayback: false,
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false,
          } as MediaTrackConstraints,
        });
      } catch (err) {
        const name = (err as DOMException)?.name;
        if (name === 'NotAllowedError' || name === 'AbortError') throw err;
        stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true });
      }
      stream.getVideoTracks().forEach((t) => t.stop());
      if (!stream.getAudioTracks().length) {
        stream.getTracks().forEach((t) => t.stop());
        setNotice(
          'No tab audio track shared. Select a browser tab and enable "Share tab audio".',
          'warn',
        );
        return null;
      }
    }
    return stream;
  } catch (err) {
    const name = (err as DOMException)?.name;
    if (name === 'NotAllowedError' || name === 'AbortError') {
      setNotice(
        mode === 'tab' ? 'Tab audio capture cancelled.' : 'Microphone permission denied.',
        'warn',
      );
    } else {
      setNotice(`Capture unavailable: ${(err as Error).message}`, 'warn');
    }
    return null;
  }
}

function processLiveAudioFrame(
  ctx: AudioContext,
  analyser: AnalyserNode,
  td: Float32Array<ArrayBuffer>,
  fd: Float32Array<ArrayBuffer>,
  mode: 'mic' | 'tab',
  muted: boolean,
  isRecording: boolean,
  isLiveOwner: boolean,
): void {
  analyser.getFloatTimeDomainData(td);
  analyser.getFloatFrequencyData(fd);
  const bands: number[] = [];
  const binHz = ctx.sampleRate / analyser.fftSize;
  for (let i = 0; i < 48; i++) {
    const hz = 40 * Math.pow(8000 / 40, i / 47);
    const k = Math.min(fd.length - 1, Math.max(1, Math.round(hz / binHz)));
    bands.push(Math.max(-96, fd[k]));
  }
  let sumSq = 0;
  for (let i = 0; i < td.length; i++) sumSq += td[i] * td[i];
  const rms = Math.sqrt(sumSq / td.length);
  const db = rms > 1e-6 ? Math.max(-96, 20 * Math.log10(rms)) : -96;
  el('lvlDb').textContent = `${db.toFixed(1)} dB`;
  el('lvlBar').style.transform = `scaleX(${clamp((db + 60) / 60, 0, 1).toFixed(3)})`;
  drawWaterfall(bands);
  const peaks = Array.from({ length: 120 }, (_, i) => td[Math.floor((i * td.length) / 120)]);
  drawWaveform(peaks);
  state.lastWaveformArr = td;
  updatePipelineViz(getCurrentPlaybackSec(), true, td);

  const now = performance.now();
  if (db < -50) {
    if (isLiveOwner) {
      if (!state.liveSilentSinceMs) state.liveSilentSinceMs = now;
    } else if (!state.recSilentSinceMs) {
      state.recSilentSinceMs = now;
    }
  } else if (isLiveOwner) {
    state.liveSilentSinceMs = 0;
  } else {
    state.recSilentSinceMs = 0;
  }
  const silentSince = isLiveOwner ? state.liveSilentSinceMs : state.recSilentSinceMs;
  const isSilent = silentSince > 0 && now - silentSince > 1800;
  updateModeBadge(mode, muted, isSilent, isRecording);

  if (state.liveTranscribeOn && now - state.lastPitchMs >= 52) {
    state.lastPitchMs = now;
    const inst = el<HTMLSelectElement>('selInstrument').value;
    const pitch = yinDetector.detect(td, ctx.sampleRate, state.refA4, inst, state.capo);
    const changed = liveTracker.push(pitch, now);
    pianoRoll.setLiveMidi(pitch ? pitch.midi : null);
    renderLiveReadout(pitch);
    if (changed) renderLiveTranscriptStrip();
  }
}

async function toggleMonitor(): Promise<void> {
  const ctx = state.liveCtx ?? state.recCtx;
  const gain = state.liveMonitorGain ?? state.recMonitorGain;
  if (!ctx || !gain) return;
  if (ctx.state === 'suspended') {
    try {
      await ctx.resume();
    } catch {
      // Continue and attempt setting gain anyway.
    }
  }
  state.monitorOn = !state.monitorOn;
  gain.gain.setTargetAtTime(state.monitorOn ? 1 : 0, ctx.currentTime, 0.015);
  const mode = state.liveMode ?? state.recSource;
  if (state.monitorOn) {
    if (mode === 'mic') {
      setNotice('Mic monitoring enabled — use headphones to avoid speaker feedback.', 'warn');
    } else {
      setNotice('Tab audio monitor enabled. If you hear echo, turn it off so the tab plays natively.', 'info');
    }
  }
  state.lastModeBadgeKey = '';
  updateMonitorUi();
  updateModeBadge(
    mode,
    state.liveCtx ? state.liveTrackMuted : state.recTrackMuted,
    false,
    state.recActive,
  );
}

function stopLive(): void {
  if (state.recActive && !state.recOwnsStream) {
    void stopRecording({
      keepBuffer: true,
      reason: 'Live capture stopped — clip saved to Recording bar.',
    });
  }
  if (state.liveRaf) cancelAnimationFrame(state.liveRaf);
  state.liveRaf = 0;
  const track = state.liveStream?.getAudioTracks()[0];
  if (track && state.liveEndHandler) {
    track.removeEventListener('ended', state.liveEndHandler);
  }
  state.liveEndHandler = null;
  state.liveStream?.getTracks().forEach((t) => t.stop());
  try {
    state.liveSrc?.disconnect();
    state.liveAnalyser?.disconnect();
    state.liveMonitorGain?.disconnect();
  } catch {
    // Ignore already disconnected nodes.
  }
  void state.liveCtx?.close();
  state.liveStream = null;
  state.liveCtx = null;
  state.liveSrc = null;
  state.liveAnalyser = null;
  state.liveMonitorGain = null;
  state.liveMode = null;
  state.liveTrackMuted = false;
  state.liveSilentSinceMs = 0;
  if (!state.recCtx) state.monitorOn = false;

  const micBtn = el('btnMic');
  const tabBtn = el('btnTabAudio');
  micBtn.textContent = 'Live Mic';
  micBtn.classList.remove('is-active');
  tabBtn.textContent = 'Tab Audio';
  tabBtn.classList.remove('is-active');

  if (liveTracker.endActiveNote()) renderLiveTranscriptStrip();
  pianoRoll.setLiveMidi(null);
  renderLiveReadout(null);
  state.lastModeBadgeKey = '';
  updateMonitorUi();
  if (!state.recActive) {
    updateModeBadge(null, false, false, false);
  }
}

async function startLive(mode: 'mic' | 'tab'): Promise<void> {
  const sameMode = state.liveMode === mode;
  stopLive();
  if (sameMode) return;

  const stream = await acquireCaptureStream(mode);
  if (!stream) return;

  try {
    const audioTrack = stream.getAudioTracks()[0];
    const onEnded = () => {
      if (state.recActive && !state.recOwnsStream) {
        void stopRecording({
          keepBuffer: true,
          reason:
            mode === 'tab'
              ? 'Tab share ended — recording saved to Recording bar.'
              : 'Microphone disconnected — recording saved to Recording bar.',
        });
      }
      stopLive();
    };
    state.liveEndHandler = onEnded;
    if (audioTrack) {
      state.liveTrackMuted = audioTrack.muted;
      audioTrack.addEventListener('ended', onEnded, { once: true });
      audioTrack.addEventListener('mute', () => {
        state.liveTrackMuted = true;
      });
      audioTrack.addEventListener('unmute', () => {
        state.liveTrackMuted = false;
        state.liveSilentSinceMs = 0;
      });
    }

    const ctx = new AudioContext();
    if (ctx.state === 'suspended') await ctx.resume();

    const src = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 4096;
    const monitorGain = ctx.createGain();
    monitorGain.gain.value = 0;

    src.connect(analyser);
    src.connect(monitorGain);
    monitorGain.connect(ctx.destination);

    state.liveStream = stream;
    state.liveCtx = ctx;
    state.liveSrc = src;
    state.liveAnalyser = analyser;
    state.liveMonitorGain = monitorGain;
    state.liveMode = mode;
    if (!state.recActive) {
      el<HTMLSelectElement>('selRecSource').value = mode;
    }
    state.liveSilentSinceMs = 0;
    state.monitorOn = false;
    state.lastPitchMs = 0;
    state.lastModeBadgeKey = '';

    liveTracker.reset();
    renderLiveReadout(null);
    renderLiveTranscriptStrip();

    const activeBtn = el(mode === 'mic' ? 'btnMic' : 'btnTabAudio');
    activeBtn.textContent = mode === 'mic' ? 'Stop Mic' : 'Stop Tab';
    activeBtn.classList.add('is-active');
    updateMonitorUi();
    updateModeBadge(mode, state.liveTrackMuted, false, state.recActive);

    if (mode === 'tab') {
      setNotice(
        'Tab audio active. Plays natively from the source tab; use Hear Audio only if tab playback is muted.',
        'info',
      );
    }

    const td = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));
    const fd = new Float32Array(new ArrayBuffer(analyser.frequencyBinCount * 4));
    const tick = () => {
      if (!state.liveCtx || !state.liveAnalyser) return;
      processLiveAudioFrame(
        state.liveCtx,
        state.liveAnalyser,
        td,
        fd,
        mode,
        state.liveTrackMuted,
        state.recActive,
        true,
      );
      state.liveRaf = requestAnimationFrame(tick);
    };
    tick();
  } catch (err) {
    stream.getTracks().forEach((t) => t.stop());
    setNotice(`Capture unavailable: ${(err as Error).message}`, 'warn');
  }
}

async function uploadBlob(
  blob: Blob,
  filename: string,
  reference?: string,
  spotifyMeta?: UrlMetadataResult | null,
  remember = false,
): Promise<void> {
  const original = blob;
  const resizeCapture = blob === state.recBlob && blob.size > MAX_UPLOAD && state.recBlobDurationSec <= 600;
  if (blob.size > MAX_UPLOAD && !resizeCapture) {
    setNotice('Choose an audio file up to 64 MB.', 'warn');
    return;
  }
  const pipe = getPipelineValues();
  const params = new URLSearchParams({
    filename,
    instrument: pipe.instrument,
    sep: pipe.separator,
    transcribe: pipe.transcriber,
  });
  setNotice(`Analyzing ${filename}…`, 'info');
  startProgressPolling(`Uploading & analyzing ${filename}…`);
  let succeeded = false;
  try {
    if (resizeCapture || (state.useBrowserDecoder && !/\.wav$/i.test(filename))) {
      blob = await decodeLocalFile(blob);
      params.set('filename', filename.replace(/\.[^.]+$/, '') + '.wav');
    }
    const res = await apiFetch<ServerStatus>(`/api/upload?${params.toString()}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: blob,
    });
    if (!res.ok || !res.data) {
      setNotice(res.error || `Upload failed (HTTP ${res.status}).`, 'err');
      return;
    }
    succeeded = true;
    clearSourceCard();
    revokeRecBlob();
    liveTracker.reset();
    renderLiveTranscriptStrip();
    await applyStatus(res.data);
    await fetchTracks();
    setDrawer('');
    if (state.view === 'home') showView('analysis');
    if (reference) {
      await linkSpotify(reference, res.data.session_rev, spotifyMeta);
      if (remember && original instanceof File) {
        try {
          await pairedAudio(reference, original);
        } catch {
          setNotice('Audio loaded, but the browser could not save a copy.', 'warn');
        }
      }
    } else setNotice('Loaded ' + filename + '.', 'ok');
      autoCaption(res.data.session_rev);
  } catch (err) {
    setNotice(`Upload failed: ${(err as Error).message}`, 'err');
  } finally {
    finishProgressPolling(succeeded);
  }
}

function setRecPreviewState(playing: boolean): void {
  state.recPreviewPlaying = playing;
  const btn = el('btnRecPlay');
  btn.textContent = playing ? 'Stop Preview' : 'Play Preview';
  btn.classList.toggle('is-active', playing);
}

function updateRecBarUi(): void {
  const bar = el('recBar');
  const sendBtn = el<HTMLButtonElement>('btnLiveSendScore');
  const sendHint = el('liveSendHint');
  const hasBlob = Boolean(state.recBlob && state.recBlobUrl);
  bar.classList.toggle('hidden', !hasBlob);
  sendBtn.disabled = !hasBlob;
  if (hasBlob && state.recBlob) {
    const srcWord = state.recBlobSource === 'tab' ? 'Tab recording' : 'Mic recording';
    el('recBarSummary').textContent = `${srcWord} · ${formatTime(state.recBlobDurationSec)} · ${formatBytes(state.recBlob.size)}`;
    const link = el<HTMLAnchorElement>('linkRecDownload');
    link.href = state.recBlobUrl!;
    sendBtn.title = 'Upload recorded clip to analyze full stems, score, and tab';
    sendHint.textContent = `${formatTime(state.recBlobDurationSec)} clip ready`;
  } else {
    el<HTMLAnchorElement>('linkRecDownload').removeAttribute('href');
    sendBtn.title = 'Record a clip to generate full score and tab';
    sendHint.textContent = 'Record a clip to send to Score & Tab';
  }
}

function revokeRecBlob(): void {
  if (!recPreviewAudio.paused) recPreviewAudio.pause();
  recPreviewAudio.currentTime = 0;
  recPreviewAudio.removeAttribute('src');
  recPreviewAudio.load();
  setRecPreviewState(false);
  if (state.recBlobUrl) {
    URL.revokeObjectURL(state.recBlobUrl);
    state.recBlobUrl = null;
  }
  state.recBlob = null;
  state.recBlobDurationSec = 0;
  state.recBlobSource = null;
  updateRecBarUi();
}

async function stopRecording(opts: { keepBuffer: boolean; reason?: string }): Promise<void> {
  if (!state.recActive && !state.recCtx && !state.recProc) return;
  const chunks = state.recChunks;
  const total = state.recTotal;
  const sr = state.recSr;
  const srcMode = state.recSource;
  const ownsStream = state.recOwnsStream;

  state.recActive = false;
  if (state.recTimerId) clearInterval(state.recTimerId);
  state.recTimerId = 0;
  if (state.recRaf) cancelAnimationFrame(state.recRaf);
  state.recRaf = 0;

  if (state.recProc) {
    state.recProc.onaudioprocess = null;
    try {
      state.recProc.disconnect();
    } catch {
      // Ignore already disconnected processor.
    }
    state.recProc = null;
  }
  if (state.recSilentGain) {
    try {
      state.recSilentGain.disconnect();
    } catch {
      // Ignore already disconnected gain.
    }
    state.recSilentGain = null;
  }

  if (ownsStream) {
    const track = state.recStream?.getAudioTracks()[0];
    if (track && state.recEndHandler) {
      track.removeEventListener('ended', state.recEndHandler);
    }
    state.recEndHandler = null;
    state.recStream?.getTracks().forEach((t) => t.stop());
    try {
      state.recSrc?.disconnect();
      state.recAnalyser?.disconnect();
      state.recMonitorGain?.disconnect();
    } catch {
      // Ignore already disconnected nodes.
    }
    const ctxToClose = state.recCtx;
    state.recCtx = null;
    state.recSrc = null;
    state.recAnalyser = null;
    state.recMonitorGain = null;
    state.recStream = null;
    state.recTrackMuted = false;
    state.recSilentSinceMs = 0;
    if (ctxToClose) await ctxToClose.close();
    if (!state.liveCtx) state.monitorOn = false;
  }
  state.recOwnsStream = false;
  state.recChunks = [];
  state.recTotal = 0;

  el('btnRecord').classList.remove('is-recording');
  el('btnRecordLabel').textContent = 'Record';
  el('btnRecDiscard').classList.add('hidden');
  el<HTMLSelectElement>('selRecSource').disabled = false;
  state.lastModeBadgeKey = '';
  updateMonitorUi();

  if (!state.liveCtx) {
    if (liveTracker.endActiveNote()) renderLiveTranscriptStrip();
    pianoRoll.setLiveMidi(null);
    renderLiveReadout(null);
    updateModeBadge(null, false, false, false);
  } else if (state.liveMode) {
    updateModeBadge(state.liveMode, state.liveTrackMuted, false, false);
  }

  if (opts.keepBuffer) {
    if (total > Math.floor(sr * 0.05)) {
      const blob = encodeWavPcm16(chunks, total, sr);
      revokeRecBlob();
      const url = URL.createObjectURL(blob);
      state.recBlob = blob;
      state.recBlobUrl = url;
      state.recBlobDurationSec = total / sr;
      state.recBlobSource = srcMode;
      recPreviewAudio.src = url;
      recPreviewAudio.load();
      el('recTimer').textContent = formatTime(state.recBlobDurationSec);
      el('recTimer').classList.remove('hidden');
      updateRecBarUi();
      setNotice(
        opts.reason || 'Recording ready — preview, analyze, download WAV, or clear.',
        'ok',
      );
    } else {
      if (!state.recBlob) {
        el('recTimer').textContent = '00:00.0';
        el('recTimer').classList.add('hidden');
      }
      setNotice('Recording too short (under 0.1s) — nothing saved.', 'warn');
    }
  } else {
    el('recTimer').textContent = '00:00.0';
    if (!state.recBlob) el('recTimer').classList.add('hidden');
  }
}

async function clearAllRecording(): Promise<void> {
  if (state.recActive) {
    await stopRecording({ keepBuffer: false });
  }
  revokeRecBlob();
  el('recTimer').textContent = '00:00.0';
  el('recTimer').classList.add('hidden');
  clearLiveTranscript();
  setNotice('Recording and live transcript cleared.', 'info');
}

async function startRecording(): Promise<void> {
  const source = el<HTMLSelectElement>('selRecSource').value === 'tab' ? 'tab' : 'mic';
  state.recSource = source;

  const reuseLive = Boolean(
    state.liveMode === source && state.liveCtx && state.liveStream && state.liveSrc,
  );
  let ctx: AudioContext;
  let src: MediaStreamAudioSourceNode;
  let stream: MediaStream;

  if (reuseLive) {
    ctx = state.liveCtx!;
    src = state.liveSrc!;
    stream = state.liveStream!;
    state.recOwnsStream = false;
  } else {
    const acquired = await acquireCaptureStream(source);
    if (!acquired) return;
    stream = acquired;
    try {
      ctx = new AudioContext();
      src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 4096;
      const monitorGain = ctx.createGain();
      monitorGain.gain.value = 0;
      src.connect(analyser);
      src.connect(monitorGain);
      monitorGain.connect(ctx.destination);
      state.recCtx = ctx;
      state.recSrc = src;
      state.recAnalyser = analyser;
      state.recMonitorGain = monitorGain;
      state.recStream = stream;
      state.recOwnsStream = true;
      state.recSilentSinceMs = 0;
      state.monitorOn = false;
    } catch (err) {
      stream.getTracks().forEach((t) => t.stop());
      setNotice(`Could not start recording: ${(err as Error).message}`, 'err');
      return;
    }
  }

  try {
    if (ctx.state === 'suspended') await ctx.resume();

    if (state.recOwnsStream) {
      const audioTrack = stream.getAudioTracks()[0];
      const onEnded = () => {
        void stopRecording({
          keepBuffer: true,
          reason:
            source === 'tab'
              ? 'Tab share ended — recording saved to Recording bar.'
              : 'Microphone disconnected — recording saved to Recording bar.',
        });
      };
      state.recEndHandler = onEnded;
      if (audioTrack) {
        state.recTrackMuted = audioTrack.muted;
        audioTrack.addEventListener('ended', onEnded, { once: true });
        audioTrack.addEventListener('mute', () => {
          state.recTrackMuted = true;
        });
        audioTrack.addEventListener('unmute', () => {
          state.recTrackMuted = false;
          state.recSilentSinceMs = 0;
        });
      }
    }

    const channels = source === 'tab' && stream.getAudioTracks()[0]?.getSettings().channelCount !== 1 ? 2 : 1;
    const proc = ctx.createScriptProcessor(4096, channels, 1);
    const silentGain = ctx.createGain();
    silentGain.gain.value = 0;

    state.recChunks = [];
    state.recTotal = 0;
    state.recSr = ctx.sampleRate;
    state.recProc = proc;
    state.recSilentGain = silentGain;
    state.recActive = true;
    state.recStartMs = performance.now();
    state.lastModeBadgeKey = '';

    proc.onaudioprocess = (ev) => {
      if (!state.recActive) return;
      const chunk = Array.from({ length: channels }, (_, ch) =>
        new Float32Array(ev.inputBuffer.getChannelData(ch)));
      state.recChunks.push(chunk);
      state.recTotal += ev.inputBuffer.length;
    };
    // Route through silentGain(0) so onaudioprocess fires cleanly without feedback or echo.
    src.connect(proc);
    proc.connect(silentGain);
    silentGain.connect(ctx.destination);

    if (state.recOwnsStream) {
      liveTracker.reset();
      state.lastPitchMs = 0;
      renderLiveReadout(null);
      renderLiveTranscriptStrip();
      const analyser = state.recAnalyser!;
      const td = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));
      const fd = new Float32Array(new ArrayBuffer(analyser.frequencyBinCount * 4));
      const tick = () => {
        if (!state.recActive || !state.recCtx || !state.recAnalyser) return;
        processLiveAudioFrame(
          state.recCtx,
          state.recAnalyser,
          td,
          fd,
          source,
          state.recTrackMuted,
          true,
          false,
        );
        state.recRaf = requestAnimationFrame(tick);
      };
      tick();
    }

    el('btnRecord').classList.add('is-recording');
    el('btnRecordLabel').textContent = 'Stop';
    el('btnRecDiscard').classList.remove('hidden');
    el<HTMLSelectElement>('selRecSource').disabled = true;
    el('recTimer').textContent = '00:00.0';
    el('recTimer').classList.remove('hidden');
    updateMonitorUi();
    updateModeBadge(
      source,
      state.recOwnsStream ? state.recTrackMuted : state.liveTrackMuted,
      false,
      true,
    );
    state.recTimerId = window.setInterval(() => {
      el('recTimer').textContent = formatTime((performance.now() - state.recStartMs) / 1000);
    }, 100);
  } catch (err) {
    setNotice(`Recording failed: ${(err as Error).message}`, 'err');
    await stopRecording({ keepBuffer: false });
  }
}

async function toggleRecord(): Promise<void> {
  if (state.recActive) {
    await stopRecording({ keepBuffer: true });
    return;
  }
  await startRecording();
}

async function analyzeRecordedClip(): Promise<void> {
  if (!state.recBlob) return;
  const analyzeBtn = el<HTMLButtonElement>('btnRecAnalyze');
  const sendBtn = el<HTMLButtonElement>('btnLiveSendScore');
  analyzeBtn.disabled = true;
  sendBtn.disabled = true;
  try {
    await uploadBlob(state.recBlob, 'recording.wav');
  } finally {
    analyzeBtn.disabled = false;
    sendBtn.disabled = !state.recBlob;
  }
}

function setRollPlayButtonUi(playing: boolean): void {
  const btn = el<HTMLButtonElement>('btnRollPlay');
  btn.textContent = playing ? 'Stop Roll' : 'Play Roll';
  btn.classList.toggle('is-active', playing);
  btn.setAttribute('aria-pressed', playing ? 'true' : 'false');
  btn.setAttribute('aria-label', playing ? 'Stop roll playback' : 'Play transcribed roll');
}

function stopRollPlay(): void {
  if (!state.rollPlaying) {
    setRollPlayButtonUi(false);
    return;
  }
  state.rollPlaying = false;
  synthEngine.stop();
  setRollPlayButtonUi(false);
  if (audioEl.paused) {
    setPlayButtonState(false);
    pianoRoll.setLiveMidi(null);
    pianoRoll.setTime(state.rollLastSec || audioEl.currentTime || 0, false);
    if (liveTracker.endActiveNote()) renderLiveTranscriptStrip();
    el('liveStatusMeta').textContent = state.liveTranscribeOn ? 'Idle' : 'Paused';
    updatePipelineViz(state.rollLastSec || audioEl.currentTime || 0, false);
  }
}

function startRollPlayFrom(startSecInput: number): void {
  const hasNotes = Boolean(state.score?.notes?.length || state.score?.tab_notes?.length);
  if (!state.score || !hasNotes) {
    setPianoRollNote('No transcribed notes available to play yet. Analyze or load a track first.');
    setNotice('No transcribed notes available for roll playback.', 'info');
    return;
  }
  audioEl.pause();
  if (!recPreviewAudio.paused) recPreviewAudio.pause();
  if (state.editedPlaying) stopEdited();

  const totalDur = Math.max(
    state.score.duration_sec || 0,
    state.durationSec || 0,
  );
  const startSec =
    totalDur > 0 && startSecInput >= totalDur - 0.1 ? 0 : Math.max(0, startSecInput);
  const speed = parseFloat(el<HTMLSelectElement>('selSpeed').value) || 1;
  const filter = state.rollSolo && state.rollMode !== 'all' ? state.rollMode : 'all';

  state.rollPlaying = true;
  state.rollLastSec = startSec;
  state.playbackLastNoteKey = '';
  state.playbackPrevSec = startSec;
  liveTracker.reset(0);
  renderLiveTranscriptStrip();
  setRollPlayButtonUi(true);
  setPlayButtonState(true);

  synthEngine.start({
    score: state.score,
    instrument: el<HTMLSelectElement>('selInstrument').value || 'guitar',
    instrumentFilter: filter,
    refA4: state.refA4,
    startSec,
    speed,
    volume: 0.92,
    loopA: state.loopA,
    loopB: state.loopB,
    loopOn: state.loopOn,
    onTick: (sec) => {
      state.rollLastSec = sec;
      el('timeCur').textContent = formatTime(sec);
      if (state.durationSec > 0 && !state.isScrubbing) {
        const frac = clamp(sec / state.durationSec, 0, 1);
        el<HTMLInputElement>('scrubber').value = String(Math.round(frac * 1000));
        el('scrubFill').style.transform = `scaleX(${frac.toFixed(4)})`;
      }
      updatePlayhead(sec);
      void fetchSnapshot(sec);
    },
    onEnd: () => {
      stopRollPlay();
    },
  });
}

function toggleRollPlay(): void {
  if (state.rollPlaying) {
    stopRollPlay();
    return;
  }
  const startAt = audioEl.currentTime || state.rollLastSec || 0;
  startRollPlayFrom(startAt);
}

function startMainSynth(mode: PlaybackSourceMode, startSec: number, speed: number): void {
  if (!state.score?.tab_notes.length) return;
  if (mode === 'simulated') {
    synthEngine.start({
      useTabs: state.dirty,
      score: state.score,
      instrument: el<HTMLSelectElement>('selInstrument').value,
      refA4: state.refA4,
      startSec,
      speed,
      volume: 0.95,
      loopA: state.loopA,
      loopB: state.loopB,
      loopOn: state.loopOn,
      onTick: (sec) => {
        state.rollLastSec = sec;
        el('timeCur').textContent = formatTime(sec);
        if (state.durationSec > 0 && !state.isScrubbing) {
          const frac = clamp(sec / state.durationSec, 0, 1);
          el<HTMLInputElement>('scrubber').value = String(Math.round(frac * 1000));
          el('scrubFill').style.transform = `scaleX(${frac.toFixed(4)})`;
        }
        updatePlayhead(sec);
        void fetchSnapshot(sec);
      },
      onEnd: () => {
        setPlayButtonState(false);
        const endSec = state.rollLastSec || audioEl.currentTime || 0;
        pianoRoll.setTime(endSec, false);
        pianoRoll.setLiveMidi(null);
        if (liveTracker.endActiveNote()) renderLiveTranscriptStrip();
        updatePipelineViz(endSec, false);
      },
    });
  } else if (mode === 'blend') {
    synthEngine.start({
      useTabs: state.dirty,
      score: state.score,
      instrument: el<HTMLSelectElement>('selInstrument').value,
      refA4: state.refA4,
      startSec,
      speed,
      volume: 0.55,
      loopA: state.loopA,
      loopB: state.loopB,
      loopOn: state.loopOn,
    });
  }
}

function startEditedFrom(startSec: number, speed?: number): void {
  if (!state.score?.tab_notes.length) return;
  const rate = speed ?? (parseFloat(el<HTMLSelectElement>('selSpeed').value) || 1);
  state.rollLastSec = startSec;
  synthEngine.start({
    useTabs: true,
    score: state.score,
    instrument: el<HTMLSelectElement>('selInstrument').value,
    refA4: state.refA4,
    startSec,
    speed: rate,
    volume: 0.9,
    loopA: state.loopA,
    loopB: state.loopB,
    loopOn: state.loopOn,
    onTick: (sec) => {
      state.rollLastSec = sec;
      updatePlayhead(sec);
      el('timeCur').textContent = formatTime(sec);
    },
    onEnd: () => stopEdited(),
  });
}

function resyncSynthIfPlaying(startSecOverride?: number, speedOverride?: number): void {
  const sec = startSecOverride ?? getCurrentPlaybackSec();
  const speed = speedOverride ?? (parseFloat(el<HTMLSelectElement>('selSpeed').value) || 1);
  if (state.rollPlaying) {
    startRollPlayFrom(sec);
  } else if (state.editedPlaying) {
    startEditedFrom(sec, speed);
  } else if (state.playbackMode === 'simulated' && synthEngine.isPlaying) {
    startMainSynth('simulated', sec, speed);
  } else if (state.playbackMode === 'blend' && !audioEl.paused) {
    startMainSynth('blend', sec, speed);
  }
}

function stopEdited(): void {
  for (const id of state.synthTimers) clearTimeout(id);
  state.synthTimers = [];
  if (!state.rollPlaying) synthEngine.stop();
  state.editedPlaying = false;
  pianoRoll.setTime(getCurrentPlaybackSec(), isAnyPlaybackActive());
  el('edPlayEdited').textContent = 'Play Edited';
  el('edPlayEdited').classList.remove('is-active');
}

function playEdited(): void {
  if (state.editedPlaying) {
    stopEdited();
    return;
  }
  if (!state.score?.tab_notes.length) return;
  stopRollPlay();
  audioEl.pause();
  if (!recPreviewAudio.paused) recPreviewAudio.pause();
  state.editedPlaying = true;
  el('edPlayEdited').textContent = 'Stop Edited';
  el('edPlayEdited').classList.add('is-active');
  startEditedFrom(getCurrentPlaybackSec());
}

function stopTransport(): void {
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = 0;
  }
}

function startTransport(): void {
  if (state.rafId || audioEl.paused || audioEl.ended) return;
  const loop = () => {
    state.rafId = 0;
    if (audioEl.paused || audioEl.ended) return;
    let t = audioEl.currentTime || 0;
    if (state.loopOn && state.loopA !== null && state.loopB !== null && t >= state.loopB) {
      audioEl.currentTime = state.loopA;
      t = state.loopA;
    }
    el('timeCur').textContent = formatTime(t);
    if (state.durationSec > 0 && !state.isScrubbing) {
      const frac = clamp(t / state.durationSec, 0, 1);
      el<HTMLInputElement>('scrubber').value = String(Math.round(frac * 1000));
      el('scrubFill').style.transform = `scaleX(${frac.toFixed(4)})`;
    }
    updatePlayhead(t);
    void fetchSnapshot(t);
    state.rafId = requestAnimationFrame(loop);
  };
  state.rafId = requestAnimationFrame(loop);
}

function updateLoop(): void {
  const parts: string[] = [];
  if (state.loopA !== null) parts.push(`A ${formatTime(state.loopA)}`);
  if (state.loopB !== null) parts.push(`B ${formatTime(state.loopB)}`);
  el('loopInfo').textContent = parts.join(' – ');
  el('btnLoopToggle').classList.toggle('is-active', state.loopOn);
  const band = el('loopBand');
  if (
    state.durationSec > 0 &&
    state.loopA !== null &&
    state.loopB !== null &&
    state.loopB > state.loopA
  ) {
    band.style.left = `${(state.loopA / state.durationSec) * 100}%`;
    band.style.width = `${((state.loopB - state.loopA) / state.durationSec) * 100}%`;
    band.classList.remove('hidden');
  } else {
    band.classList.add('hidden');
  }
  if (synthEngine.isPlaying) {
    resyncSynthIfPlaying();
  }
}

function bindDragAndDrop(): void {
  const host = el('dropHost');
  const overlay = el('dropOverlay');
  let depth = 0;

  window.addEventListener('dragenter', (ev) => {
    if (!ev.dataTransfer?.types.includes('Files')) return;
    depth += 1;
    host.classList.add('is-dragover');
    overlay.classList.remove('hidden');
  });
  window.addEventListener('dragover', (ev) => {
    if (!ev.dataTransfer?.types.includes('Files')) return;
    ev.preventDefault();
  });
  window.addEventListener('dragleave', () => {
    depth = Math.max(0, depth - 1);
    if (depth === 0) {
      host.classList.remove('is-dragover');
      overlay.classList.add('hidden');
    }
  });
  window.addEventListener('drop', (ev) => {
    depth = 0;
    host.classList.remove('is-dragover');
    overlay.classList.add('hidden');
    const file = ev.dataTransfer?.files?.[0];
    if (!file) return;
    ev.preventDefault();
    if (!ALLOWED_EXT_RE.test(file.name)) {
      setNotice('Unsupported file format. Drop WAV, MP3, FLAC, OGG, Opus, M4A, or WebM.', 'warn');
      return;
    }
    void uploadBlob(file, file.name);
  });
}

function setDrawer(id: string): void {
  document.querySelectorAll<HTMLElement>('.drawer').forEach((panel) => {
    const homeInput = state.view === 'home' && panel.id === 'sources';
    panel.hidden = !homeInput && panel.id !== id;
  });
  document.querySelectorAll<HTMLButtonElement>('[data-drawer]').forEach((button) => {
    button.setAttribute('aria-expanded', String(button.dataset.drawer === id));
  });
  if (id === 'sources') showLinkPanel(true);
  if (id) window.scrollTo(0, 0);
}

function setOptions(open: boolean): void {
  el('playOptions').hidden = !open;
  el('toggleOptions').setAttribute('aria-expanded', String(open));
}

function expandChart(expanded: boolean): void {
  el('dropHost').classList.toggle('expanded', expanded);
  el('expandScope').setAttribute('aria-pressed', String(expanded));
  el('expandScope').title = expanded ? 'Restore analyzer' : 'Expand spectrum';
  el('expandScope').setAttribute('aria-label', el('expandScope').title);
}

// The hash holds only the public view name. Audio and edits stay in this session.
function restoreView(): void {
  if (location.hash && !location.hash.startsWith('#/')) return;
  const name = location.hash.slice(2) || 'home';
  const target = document.getElementById('view-' + name);
  if (target?.closest('#studioNav') && target.dataset.view === name) showView(name, false);
}

function showView(view: string, addHistory = true): void {
  if (addHistory && state.view !== view) history.pushState(null, '', '#/' + view);
  if (view === 'karaoke' && state.view !== view) {
    stopRollPlay();
    stopEdited();
    document.querySelector<HTMLButtonElement>('[data-pbmode="original"]')?.click();
    if (state.stem !== 'mix' && state.durationSec) switchStem('mix');
    setPlayButtonState(!audioEl.paused);
  }
  if (state.view === 'keys') pianoRoll.setTime(getCurrentPlaybackSec(), false);
  state.view = view;
  document.body.classList.toggle('at-home', view === 'home');
  const name = el('view-' + view).textContent!.trim();
  el('viewTitle').textContent = name;
  document.title = name + ' · Overtone';
  const trackPicker = document.querySelector<HTMLButtonElement>('.track-heading button[data-view]')!;
  trackPicker.disabled = view === 'library';
  setDrawer(state.recActive || state.liveCtx ? 'capture' : '');
  if (view === 'home') showLinkPanel(false);
  expandChart(false);
  document.querySelectorAll<HTMLElement>('[data-screen]').forEach((panel) => {
    panel.hidden = panel.dataset.screen !== view;
  });
  document.querySelectorAll<HTMLButtonElement>('[data-view]:not(#viewSwitcher [data-view])').forEach((button) => {
    button.setAttribute('aria-pressed', String(button.dataset.view === view));
  });
  if (view === 'score') renderScore();
  karaoke.setVisible(view === 'karaoke');
  if (view === 'keys') pianoRoll.resize();
  if (view === 'pipeline') pipelineViz.resize();
  if (view === 'captions') state.nextLyricIdx = -1;
  updatePlayhead(getCurrentPlaybackSec());
  window.scrollTo(0, 0);
}

function isSpotifyInput(input: string): boolean {
  return /^(?:spotify:(?:track|episode|album|playlist):|(?:https?:\/\/)?open\.spotify\.com\/(?:intl-[a-z]{2,3}(?:-[a-z]{2,4})?\/)?(?:embed\/)?(?:track|episode|album|playlist)(?:\/|$))/i.test(input);
}

function bindEvents(): void {
  setupHome();
  const tone = el<HTMLSelectElement>('pianoTone');
  const style = el<HTMLSelectElement>('noteStyle');
  const express = () => synthEngine.setExpression(tone.value, style.value);
  tone.onchange = style.onchange = express;
  for (const key of ['autoLyrics', 'onlineLyrics']) {
    const toggle = el<HTMLInputElement>(key);
    try { toggle.checked = localStorage.getItem('overtone-' + key) !== 'off'; } catch { /* private session */ }
    toggle.onchange = () => {
      try { localStorage.setItem('overtone-' + key, toggle.checked ? 'on' : 'off'); } catch { /* session only */ }
    };
  }
  setupLearn(el('learn'), showView);
  karaoke = setupKaraoke(el('karaoke'), audioEl, seekTo, () => {
    if (state.durationSec) showView('captions');
    else setDrawer('sources');
  });
  spotifyLibrary = setupSpotifyLibrary(el('spotifyLibrary'), (url) => {
    setDrawer('');
    renderSpotifyCard({ official_url: url });
    void fetchSpotifyMetadata(url);
  }, (url) => {
    if (el('sourceCard').dataset.spotifyUrl === url) clearSourceCard();
    void pairedAudio(url, null).catch(() => setNotice('Could not delete the browser copy.', 'warn'));
  });
  el('homeLive').addEventListener('click', () => {
    showView('analysis');
    setDrawer('capture');
    el('btnMic').focus();
  });
  document.querySelectorAll<HTMLButtonElement>('[data-view]:not(#viewSwitcher [data-view])').forEach((button) => {
    button.addEventListener('click', () => showView(button.dataset.view!));
  });
  document.querySelectorAll<HTMLButtonElement>('[data-drawer]').forEach((button) => {
    const id = button.dataset.drawer!;
    button.addEventListener('click', () => setDrawer(el(id).hidden ? id : ''));
  });
  document.querySelectorAll<HTMLButtonElement>('.drawer [data-close]').forEach((close) => {
    close.onclick = () => {
      const opener = document.querySelector<HTMLElement>('[data-drawer][aria-expanded="true"]');
      setDrawer('');
      if (opener?.offsetWidth) opener.focus();
      else el('openMenu').focus();
    };
  });
  el('toggleOptions').addEventListener('click', () => setOptions(el('playOptions').hidden));
  el('btnMute').addEventListener('click', toggleMasterMute);
  const volSlider = el<HTMLInputElement>('volSlider');
  volSlider.addEventListener('input', () => {
    const next = clamp((parseFloat(volSlider.value) || 0) / 100, 0, 1);
    state.masterVolume = next;
    state.masterMuted = next <= 0;
    saveMasterAudioPrefs();
    applyMasterVolume();
  });
  el('fullMix').addEventListener('click', () => switchStem('mix'));
  el('expandScope').addEventListener('click', () => {
    expandChart(!el('dropHost').classList.contains('expanded'));
  });
  for (const id of ['showCurve', 'showWaterfall']) {
    el(id).addEventListener('click', () => {
      for (const mode of ['showCurve', 'showWaterfall']) {
        el(mode).classList.toggle('is-active', mode === id);
        el(mode).setAttribute('aria-pressed', String(mode === id));
      }
      const waterfall = id === 'showWaterfall';
      el('spectrumLegend').textContent = waterfall ? 'FFT history' : 'Spectrum';
      el('peakLegend').textContent = waterfall ? 'Live profile' : 'Peak hold';
      visualizer.setWaterfall(waterfall);
    });
  }
  el('ccToggle').addEventListener('click', () => {
    if (!state.lyricLines.length) {
      showView('captions');
      return;
    }
    state.captionsVisible = !state.captionsVisible;
    el('ccToggle').setAttribute('aria-pressed', String(state.captionsVisible));
    updateSyncedLyricBar(state.activeLyricIdx);
  });
  el('noticeDismiss').addEventListener('click', () => el('statusNotice').classList.add('hidden'));
  el('btnUpload').addEventListener('click', () => el<HTMLInputElement>('fileInput').click());
  el<HTMLInputElement>('fileInput').addEventListener('change', (ev) => {
    const input = ev.target as HTMLInputElement;
    const file = input.files?.[0];
    if (file) void uploadBlob(file, file.name);
    input.value = '';
  });
  el('btnRecord').addEventListener('click', () => void toggleRecord());
  el('btnRecDiscard').addEventListener('click', () => void clearAllRecording());
  el('btnMic').addEventListener('click', () => void startLive('mic'));
  el('btnTabAudio').addEventListener('click', () => void startLive('tab'));
  el('btnMonitor').addEventListener('click', () => void toggleMonitor());
  el('btnRecAnalyze').addEventListener('click', () => void analyzeRecordedClip());
  el('btnRecClear').addEventListener('click', () => void clearAllRecording());
  el('btnRecPlay').addEventListener('click', () => {
    if (!state.recBlobUrl) return;
    if (recPreviewAudio.paused) {
      audioEl.pause();
      stopEdited();
      void recPreviewAudio.play();
    } else {
      recPreviewAudio.pause();
    }
  });
  recPreviewAudio.addEventListener('play', () => setRecPreviewState(true));
  recPreviewAudio.addEventListener('pause', () => setRecPreviewState(false));
  recPreviewAudio.addEventListener('ended', () => setRecPreviewState(false));

  el('btnLiveTranscribe').addEventListener('click', () => {
    state.liveTranscribeOn = !state.liveTranscribeOn;
    const btn = el<HTMLButtonElement>('btnLiveTranscribe');
    btn.classList.toggle('is-active', state.liveTranscribeOn);
    btn.setAttribute('aria-pressed', state.liveTranscribeOn ? 'true' : 'false');
    if (!state.liveTranscribeOn) {
      if (liveTracker.endActiveNote()) renderLiveTranscriptStrip();
      pianoRoll.setLiveMidi(null);
      renderLiveReadout(null);
    } else if (!state.liveCtx && !state.recActive) {
      renderLiveReadout(null);
    }
    state.lastModeBadgeKey = '';
    updateModeBadge(
      state.liveMode ?? (state.recActive ? state.recSource : null),
      state.liveCtx ? state.liveTrackMuted : state.recTrackMuted,
      false,
      state.recActive,
    );
  });
  el('btnLiveClear').addEventListener('click', clearLiveTranscript);
  el('btnLiveSendScore').addEventListener('click', () => void analyzeRecordedClip());
  el<HTMLSelectElement>('selInstrument').addEventListener('change', (ev) => {
    const inst = (ev.target as HTMLSelectElement).value;
    liveTracker.recomputePositions(inst, state.capo);
    renderLiveTranscriptStrip();
    const cur = liveTracker.getCurrent();
    if (cur) renderLiveReadout(cur);
  });

  const btnReanalyze = el<HTMLButtonElement>('btnReanalyze');
  btnReanalyze.addEventListener('click', async () => {
    const pipe = getPipelineValues();
    btnReanalyze.disabled = true;
    btnReanalyze.textContent = 'Analyzing…';
    setNotice('Re-analyzing track…', 'info');
    startProgressPolling('Analyzing track…');
    let succeeded = false;
    try {
      const res = await apiFetch<ServerStatus>('/api/reanalyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          instrument: pipe.instrument,
          separator: pipe.separator,
          transcriber: pipe.transcriber,
        }),
      });
      if (res.ok && res.data) {
        succeeded = true;
        await applyStatus(res.data);
        await fetchTracks();
        setNotice('Analysis updated.', 'ok');
      } else {
        setNotice(res.error || 'Re-analysis failed.', 'err');
      }
    } catch (err) {
      setNotice(`Re-analysis failed: ${(err as Error).message}`, 'err');
    } finally {
      finishProgressPolling(succeeded);
      btnReanalyze.disabled = false;
      btnReanalyze.textContent = 'Analyze';
    }
  });

  const urlInput = el<HTMLInputElement>('urlInput');
  const rights = document.querySelector<HTMLElement>('#sources .check-rights')!;
  const btnUrlGo = el<HTMLButtonElement>('btnUrlGo');
  const syncRights = () => {
    const input = urlInput.value.trim();
    const spotify = isSpotifyInput(input);
    rights.hidden = spotify || !/^https?:\/\//i.test(input);
    if (!btnUrlGo.disabled) btnUrlGo.textContent = spotify ? 'Add to library' : 'Open';
    if (rights.hidden) el<HTMLInputElement>('chkRights').checked = false;
  };
  urlInput.addEventListener('input', syncRights);
  syncRights();
  document.addEventListener('securitypolicyviolation', (event) => {
    if (event.effectiveDirective !== 'frame-src' || el('sourceCard').classList.contains('hidden')) return;
    setNotice('This server blocks the player. Choose Open in Spotify, or restart with the updated studio server.', 'warn');
  });
  el<HTMLFormElement>('urlForm').addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const input = urlInput.value.trim();
    if (!input) {
      urlInput.focus();
      setNotice('Paste a song link or type a track title to import or search.', 'warn');
      return;
    }
    if (isSpotifyInput(input)) {
      const link = spotifyShareUrl(input);
      if (!link) {
        setNotice('Copy a Spotify track, album, playlist or episode link from Share.', 'warn');
        return;
      }
      el('statusNotice').classList.add('hidden');
      if (state.view !== 'home') setDrawer('');
      renderSpotifyCard({ official_url: link });
      void fetchSpotifyMetadata(link);
      return;
    }
    const pipe = getPipelineValues();
    btnUrlGo.disabled = true;
    btnUrlGo.textContent = 'Opening…';
    clearSourceCard();
    setNotice('Checking source…', 'info');
    startProgressPolling('Opening source…');
    let succeeded = false;
    try {
      const res = await apiFetch<UrlMetadataResult>('/api/import-url', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          input,
          confirm_rights: el<HTMLInputElement>('chkRights').checked,
          instrument: pipe.instrument,
          separator: pipe.separator,
          transcriber: pipe.transcriber,
        }),
      });
      const d = res.data;
      if (res.ok && d && typeof d.session_rev === 'number') {
        succeeded = true;
        await applyStatus(d as ServerStatus);
        await fetchTracks();
        setDrawer('');
        if (state.view === 'home') showView('analysis');
        setNotice(`Imported ${d.track_title ?? 'track'}.`, 'ok');
        autoCaption(d.session_rev);
        return;
      }
      if (d?.provider === 'spotify') {
        el('statusNotice').classList.add('hidden');
        renderSpotifyCard(d);
        return;
      }
      const links: ImportUrlLink[] = [];
      if (d?.official_url) links.push({ label: 'Open Link', url: d.official_url });
      if (d?.youtube_search_url) links.push({ label: 'Find on YouTube', url: d.youtube_search_url });
      if (d?.search_links) links.push(...d.search_links);
      const rawMsg = d?.message || d?.error || res.error || 'Source unavailable.';
      const msg =
        d?.code === 'ytdlp_disabled' || rawMsg.includes('--allow-ytdlp')
          ? 'Direct URL import is disabled on this server (--no-ytdlp). Restart without --no-ytdlp, upload a local file, or capture tab audio.'
          : rawMsg;
      const isYouTube = d?.provider === 'youtube' || /youtube\.com|youtu\.be/i.test(input);
      if (isYouTube && (d?.title || safeExternalHref(d?.thumbnail_url))) {
        renderYouTubePreviewCard(d ?? {}, links, msg);
      }
      const offerCapture = Boolean(
        d?.supports_live_tab_capture ||
        d?.code === 'ytdlp_disabled' ||
        d?.code === 'ytdlp_missing' ||
        d?.code === 'search_links' ||
        isYouTube ||
        (d?.search_links && d.search_links.length > 0),
      );
      const captureAction = offerCapture
        ? { label: 'Capture Tab Audio', onClick: () => void startLive('tab') }
        : undefined;
      const suggestedCmd = d?.suggested_command?.trim() || undefined;
      setNotice(msg, res.ok ? 'info' : 'warn', links, captureAction, suggestedCmd);
    } catch (err) {
      setNotice(`Import failed: ${(err as Error).message}`, 'err');
    } finally {
      finishProgressPolling(succeeded);
      btnUrlGo.disabled = false;
      syncRights();
    }
  });

  el('btnClearTrack').addEventListener('click', async () => {
    stopLive();
    if (state.lyricsSaveTimer) {
      window.clearTimeout(state.lyricsSaveTimer);
      state.lyricsSaveTimer = 0;
    }
    state.lyricsDirtySave = false;
    stopLiveCaptions();
    stopRollPlay();
    stopEdited();
    revokeRecBlob();
    liveTracker.reset();
    renderLiveTranscriptStrip();
    audioEl.pause();
    const res = await apiFetch<ServerStatus>('/api/clear', { method: 'POST' });
    if (res.ok && res.data) {
      clearSourceCard();
      state.score = null;
      state.stemPresence = {};
      state.lastSnapshot = null;
      state.lastWaveformArr = null;
      state.playbackLastNoteKey = '';
      state.playbackPrevSec = -1;
      state.rollLastSec = 0;
      pianoRoll.setScore(null);
      pipelineViz.clear();
      setPianoRollNote('');
      state.lyricLines = [];
      state.vocalPhrases = [];
      updateVocalPhraseCount();
      renderLyricsList();
      if (state.lyricsEditorOpen) {
        el<HTMLTextAreaElement>('lyricsTextarea').value = '';
      }
      await applyStatus(res.data);
      await fetchTracks();
      setNotice('Track cleared. Load audio, record, or import a link.', 'info');
    } else {
      setNotice(res.error || 'Could not clear track on server.', 'warn');
    }
  });

  el('captionTrack').addEventListener('click', () => void getLyrics('whisper'));
  el('btnCaptionYoutube').addEventListener('click', () => void getLyrics('youtube'));
  el('retryLyrics').addEventListener('click', () => {
    if (state.transcribingTrack) cancelLyrics();
    else void getLyrics('auto');
  });
  el('songSearch').addEventListener('submit', (event) => {
    event.preventDefault();
    void getLyrics('search');
  });
  el<HTMLSelectElement>('captionStem').addEventListener('change', () => {
    state.captionStemUserChosen = true;
  });
  el('openReference').addEventListener('click', () => {
    const cached = state.spotifyMeta?.official_url === state.spotifyUrl ? state.spotifyMeta : null;
    renderSpotifyCard(cached ?? { official_url: state.spotifyUrl });
    if (state.spotifyUrl && !cached?.title) void fetchSpotifyMetadata(state.spotifyUrl);
  });
  el('btnLiveCaptions').addEventListener('click', toggleLiveCaptions);
  el('selCapLang').addEventListener('change', () => {
    refreshCaptionControls();
    if (state.liveCaptionsOn) {
      stopLiveCaptions();
      toggleLiveCaptions();
    }
  });
  el('btnLyricStamp').addEventListener('click', stampLyricLine);
  el<HTMLInputElement>('lyricStampInput').addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter') {
      ev.preventDefault();
      stampLyricLine();
    }
  });
  el('btnLyricsEdit').addEventListener('click', () => {
    setLyricsEditorOpen(!state.lyricsEditorOpen);
  });
  el('btnLyricsAlign').addEventListener('click', () => {
    const area = el<HTMLTextAreaElement>('lyricsTextarea');
    const raw = area.value;
    if (!raw.trim()) {
      setNotice('Paste lyric lines first to auto-align.', 'warn');
      return;
    }
    const { lines, usedLrc } = parseEditorTextToLines(raw);
    if (!lines.length) {
      setNotice('No non-empty lyric lines found to align.', 'warn');
      return;
    }
    area.value = formatLrc(lines);
    if (usedLrc) {
      setCapStatus('Timestamps kept', 'ok');
    } else if (state.vocalPhrases.length > 0) {
      setCapStatus(`Aligned to ${state.vocalPhrases.length} phrase${state.vocalPhrases.length === 1 ? '' : 's'}`, 'ok');
    } else {
      setCapStatus('Evenly distributed', 'ok');
    }
  });
  el('btnLyricsSave').addEventListener('click', async () => {
    const raw = el<HTMLTextAreaElement>('lyricsTextarea').value;
    if (!raw.trim()) {
      const ok = await saveLyrics([], 'Cleared');
      if (ok) setLyricsEditorOpen(false);
      return;
    }
    const { lines } = parseEditorTextToLines(raw);
    const ok = await saveLyrics(lines, `Saved ${lines.length} line${lines.length === 1 ? '' : 's'}`);
    if (ok) setLyricsEditorOpen(false);
  });
  el('btnLyricsImport').addEventListener('click', () => el<HTMLInputElement>('lrcFileInput').click());
  el<HTMLInputElement>('lrcFileInput').addEventListener('change', async (ev) => {
    const input = ev.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file) return;
    if (state.transcribingTrack) cancelLyrics();
    const rev = state.sessionRev;
    try {
      const text = await file.text();
      if (rev !== state.sessionRev) return;
      const { lines, usedLrc } = parseEditorTextToLines(text);
      if (!lines.length) {
        setNotice('Selected file contains no lyric lines.', 'warn');
        return;
      }
      await saveLyrics(lines, usedLrc ? `Imported ${lines.length}` : `Aligned ${lines.length}`);
      setNotice(
        usedLrc
          ? `Imported ${lines.length} timestamped lyric line${lines.length === 1 ? '' : 's'}.`
          : `Imported and aligned ${lines.length} lyric line${lines.length === 1 ? '' : 's'}.`,
        'ok',
      );
    } catch (err) {
      setNotice(`Could not read lyric file: ${(err as Error).message}`, 'err');
    }
  });
  el('btnLyricsExportLrc').addEventListener('click', () => {
    if (!state.lyricLines.length) {
      setNotice('No lyrics to export.', 'warn');
      return;
    }
    const title = el('trackTitle').textContent?.trim() || 'Overtone Track';
    const base = title.replace(/[^a-z0-9-_]+/gi, '_').replace(/^_+|_+$/g, '') || 'lyrics';
    downloadTextFile(`${base}.lrc`, formatLrc(state.lyricLines, title), 'text/plain;charset=utf-8');
  });
  el('btnLyricsExportTxt').addEventListener('click', () => {
    if (!state.lyricLines.length) {
      setNotice('No lyrics to export.', 'warn');
      return;
    }
    const title = el('trackTitle').textContent?.trim() || 'Overtone Track';
    const base = title.replace(/[^a-z0-9-_]+/gi, '_').replace(/^_+|_+$/g, '') || 'lyrics';
    downloadTextFile(`${base}.txt`, formatPlainLyrics(state.lyricLines), 'text/plain;charset=utf-8');
  });
  el('btnLyricsCopy').addEventListener('click', async () => {
    if (!state.lyricLines.length) {
      setNotice('No lyrics to copy.', 'warn');
      return;
    }
    const text = formatPlainLyrics(state.lyricLines);
    try {
      await navigator.clipboard.writeText(text);
      setCapStatus('Copied', 'ok');
    } catch {
      setNotice('Clipboard access was denied. Use Export .txt instead.', 'warn');
    }
  });
  el('btnLyricsClear').addEventListener('click', async () => {
    if (state.transcribingTrack) cancelLyrics();
    if (state.lyricsSaveTimer) {
      window.clearTimeout(state.lyricsSaveTimer);
      state.lyricsSaveTimer = 0;
    }
    state.lyricsDirtySave = false;
    stopLiveCaptions();
    state.lyricLines = [];
    renderLyricsList();
    if (state.lyricsEditorOpen) {
      el<HTMLTextAreaElement>('lyricsTextarea').value = '';
    }
    await saveLyrics([], 'Cleared');
  });

  document.querySelectorAll('#playbackModeSwitcher button').forEach((b) => {
    b.addEventListener('click', () => {
      const mode = ((b as HTMLButtonElement).dataset.pbmode ||
        'original') as PlaybackSourceMode;
      if (mode !== 'original' && state.stem !== 'mix') {
        state.studioMixer?.stop();
        audioEl.muted = false;
      }
      state.playbackMode = mode;
      document
        .querySelectorAll('#playbackModeSwitcher button')
        .forEach((x) => x.classList.toggle('is-active', x === b));
      audioEl.volume = clamp(
        (mode === 'simulated' ? 0 : mode === 'blend' ? 0.6 : 1) * effectiveMasterVolume(),
        0,
        1,
      );
      synthEngine.setVolume(mode === 'simulated' ? 0.95 : mode === 'blend' ? 0.55 : 0);
      if (mode === 'original') synthEngine.stop();
    });
  });

  el('btnPlay').addEventListener('click', () => {
    const isPlaying = !audioEl.paused || synthEngine.isPlaying || state.rollPlaying;
    if (!isPlaying) {
      if (!recPreviewAudio.paused) recPreviewAudio.pause();
      stopRollPlay();
      stopEdited();
      const speed = parseFloat(el<HTMLSelectElement>('selSpeed').value) || 1;
      const mode = state.playbackMode;
      const startSec = getCurrentPlaybackSec();
      if (mode === 'simulated' && state.score?.tab_notes.length) {
        audioEl.volume = 0;
        setPlayButtonState(true);
        startMainSynth('simulated', startSec, speed);
        return;
      }
      audioEl.volume = clamp((mode === 'blend' ? 0.6 : 1) * effectiveMasterVolume(), 0, 1);
      audioEl.playbackRate = speed;
      try {
        if (Math.abs(audioEl.currentTime - startSec) > 0.001) audioEl.currentTime = startSec;
      } catch {
        // Ignore before metadata loads.
      }
      void audioEl.play();
      if (mode === 'blend' && state.score?.tab_notes.length) {
        startMainSynth('blend', startSec, speed);
      }
    } else {
      const pauseSec = getCurrentPlaybackSec();
      state.rollLastSec = pauseSec;
      audioEl.pause();
      stopRollPlay();
      synthEngine.stop();
      setPlayButtonState(false);
      pianoRoll.setTime(pauseSec, false);
      pianoRoll.setLiveMidi(null);
      if (liveTracker.endActiveNote()) renderLiveTranscriptStrip();
      updatePipelineViz(pauseSec, false);
    }
  });
  audioEl.addEventListener('play', () => {
    if (el('sourceCard').dataset.spotifyUrl) clearSourceCard();
    if (state.rollPlaying) stopRollPlay();
    setPlayButtonState(true);
    if (state.stem !== 'mix' && state.studioMixer) state.studioMixer.sync();
    startTransport();
  });
  audioEl.addEventListener('playing', () => {
    if (state.stem !== 'mix' && state.studioMixer) state.studioMixer.sync();
    startTransport();
  });
  audioEl.addEventListener('seeked', () => {
    if (state.stem !== 'mix' && state.studioMixer) state.studioMixer.sync();
    if (!audioEl.paused && !audioEl.ended) startTransport();
  });
  audioEl.addEventListener('seeking', () => {
    if (state.stem !== 'mix') state.studioMixer?.stop();
  });
  audioEl.addEventListener('waiting', () => {
    if (state.stem !== 'mix') state.studioMixer?.stop();
  });
  audioEl.addEventListener('ratechange', () => {
    if (state.stem !== 'mix' && state.studioMixer) state.studioMixer.sync();
  });
  audioEl.addEventListener('timeupdate', () => {
    if (state.stem !== 'mix' && state.studioMixer && !audioEl.paused &&
        audioEl.readyState >= HTMLMediaElement.HAVE_FUTURE_DATA) {
      state.studioMixer.sync();
    }
  });
  audioEl.addEventListener('emptied', () => {
    stopTransport();
    if (state.stem !== 'mix') state.studioMixer?.stop();
  });
  audioEl.addEventListener('pause', () => {
    stopTransport();
    if (state.stem !== 'mix') state.studioMixer?.stop();
    if (!synthEngine.isPlaying && !state.rollPlaying) {
      setPlayButtonState(false);
      pianoRoll.setTime(audioEl.currentTime || 0, false);
      pianoRoll.setLiveMidi(null);
      if (liveTracker.endActiveNote()) renderLiveTranscriptStrip();
      updatePipelineViz(audioEl.currentTime || 0, false);
    }
  });
  audioEl.addEventListener('ended', () => {
    stopTransport();
    if (state.stem !== 'mix') state.studioMixer?.stop();
    stopRollPlay();
    synthEngine.stop();
    setPlayButtonState(false);
    pianoRoll.setTime(audioEl.currentTime || 0, false);
    pianoRoll.setLiveMidi(null);
    if (liveTracker.endActiveNote()) renderLiveTranscriptStrip();
    updatePipelineViz(audioEl.currentTime || 0, false);
  });

  el('syncedLyricBar').addEventListener('click', () => {
    showView('captions');
  });

  el('btnTogglePipelineViz').addEventListener('click', () => {
    state.pipelineVizCollapsed = !state.pipelineVizCollapsed;
    const body = el('pipelineVizBody');
    const btn = el<HTMLButtonElement>('btnTogglePipelineViz');
    body.classList.toggle('hidden', state.pipelineVizCollapsed);
    btn.textContent = state.pipelineVizCollapsed ? 'Show' : 'Hide';
    btn.setAttribute('aria-expanded', state.pipelineVizCollapsed ? 'false' : 'true');
    if (!state.pipelineVizCollapsed) {
      pipelineViz.resize();
      updatePipelineViz();
    }
  });

  el('btnRollPlay').addEventListener('click', toggleRollPlay);
  el('btnRollSolo').addEventListener('click', () => {
    state.rollSolo = !state.rollSolo;
    const btn = el<HTMLButtonElement>('btnRollSolo');
    btn.classList.toggle('is-active', state.rollSolo);
    btn.setAttribute('aria-pressed', state.rollSolo ? 'true' : 'false');
    if (state.rollPlaying) {
      startRollPlayFrom(state.rollLastSec || audioEl.currentTime || 0);
    }
  });

  document.querySelectorAll('#rollModeSwitcher button').forEach((b) => {
    b.addEventListener('click', () => {
      const btn = b as HTMLButtonElement;
      const mode = (btn.dataset.rollmode || 'all') as RollMode;
      state.rollMode = mode;
      state.rollArrangeMode = false;
      const selArrange = document.getElementById('selRollArrange') as HTMLSelectElement | null;
      if (selArrange) {
        selArrange.value = '';
        selArrange.classList.remove('is-active');
      }
      document
        .querySelectorAll('#rollModeSwitcher button')
        .forEach((x) => {
          x.classList.toggle('is-active', x === b);
          x.setAttribute('aria-pressed', String(x === b));
        });
      setPianoRollArrangeMode(false, mode);
      setPianoRollNote('');
      if (state.rollPlaying) {
        startRollPlayFrom(state.rollLastSec || audioEl.currentTime || 0);
      }
    });
  });

  document.getElementById('selRollArrange')?.addEventListener('change', (ev) => {
    const sel = ev.target as HTMLSelectElement;
    const target = sel.value as RollMode | '';
    if (!target) {
      state.rollArrangeMode = false;
      state.rollMode = 'all';
      sel.classList.remove('is-active');
      document.querySelectorAll('#rollModeSwitcher button').forEach((x) => {
        const active = (x as HTMLButtonElement).dataset.rollmode === 'all';
        x.classList.toggle('is-active', active);
        x.setAttribute('aria-pressed', String(active));
      });
      setPianoRollArrangeMode(false, 'all');
      setPianoRollNote('');
    } else {
      state.rollArrangeMode = true;
      state.rollMode = target;
      sel.classList.add('is-active');
      document.querySelectorAll('#rollModeSwitcher button').forEach((x) => {
        x.classList.remove('is-active');
        x.setAttribute('aria-pressed', 'false');
      });
      setPianoRollArrangeMode(true, target);
      const label = getRollModeLabel(target);
      setPianoRollNote(`Arranged for ${label} (not detected as a separate stem)`, true);
    }
    if (state.rollPlaying) {
      startRollPlayFrom(state.rollLastSec || audioEl.currentTime || 0);
    }
  });

  el<HTMLSelectElement>('selRollLookahead').addEventListener('change', (ev) => {
    const sec = clamp(Number((ev.target as HTMLSelectElement).value) || 3, 1, 10);
    pianoRoll.setLookAheadSec(sec);
  });

  el('btnRestart').addEventListener('click', () => {
    seekTo(state.loopOn && state.loopA !== null ? state.loopA : 0);
    void audioEl.play();
  });
  el<HTMLSelectElement>('selSpeed').addEventListener('change', (ev) => {
    const speed = parseFloat((ev.target as HTMLSelectElement).value) || 1;
    audioEl.playbackRate = speed;
    if (synthEngine.isPlaying) {
      resyncSynthIfPlaying(getCurrentPlaybackSec(), speed);
    }
  });

  const scrubber = el<HTMLInputElement>('scrubber');
  scrubber.addEventListener('pointerdown', () => {
    state.isScrubbing = true;
  });
  scrubber.addEventListener('input', (ev) => {
    state.isScrubbing = true;
    if (state.durationSec > 0) {
      const frac = clamp(parseFloat((ev.target as HTMLInputElement).value) / 1000, 0, 1);
      el('scrubFill').style.transform = `scaleX(${frac.toFixed(4)})`;
      el('timeCur').textContent = formatTime(frac * state.durationSec);
    }
  });
  scrubber.addEventListener('change', (ev) => {
    state.isScrubbing = false;
    if (state.durationSec > 0) {
      seekTo((parseFloat((ev.target as HTMLInputElement).value) / 1000) * state.durationSec);
    }
  });
  window.addEventListener('pointerup', () => {
    state.isScrubbing = false;
  });

  document.querySelectorAll('#stemSwitcher button').forEach((b) => {
    b.addEventListener('click', () => switchStem((b as HTMLButtonElement).dataset.stem || 'mix'));
  });
  el('btnLoopA').addEventListener('click', () => {
    state.loopA = getCurrentPlaybackSec();
    updateLoop();
  });
  el('btnLoopB').addEventListener('click', () => {
    state.loopB = getCurrentPlaybackSec();
    if (state.loopA !== null && state.loopB > state.loopA) state.loopOn = true;
    updateLoop();
  });
  el('btnLoopToggle').addEventListener('click', () => {
    state.loopOn = !state.loopOn;
    updateLoop();
  });
  el('btnLoopClear').addEventListener('click', () => {
    state.loopA = null;
    state.loopB = null;
    state.loopOn = false;
    updateLoop();
  });

  document.querySelectorAll('#viewSwitcher button').forEach((b) => {
    b.addEventListener('click', () => {
      const btn = b as HTMLButtonElement;
      state.scoreView = (btn.dataset.scoreView || 'both') as ScoreViewMode;
      document.querySelectorAll('#viewSwitcher button').forEach((x) => {
        const active = x === b;
        x.classList.toggle('is-active', active);
        x.setAttribute('aria-pressed', String(active));
      });
      renderScore();
    });
  });

  el<HTMLSelectElement>('selCapo').addEventListener('change', (ev) => {
    state.capo = clamp(Math.round(Number((ev.target as HTMLSelectElement).value) || 0), 0, 12);
    pianoRoll.setCapo(state.capo);
    liveTracker.recomputePositions(el<HTMLSelectElement>('selInstrument').value, state.capo);
    renderLiveTranscriptStrip();
    const cur = liveTracker.getCurrent();
    if (cur) renderLiveReadout(cur);
    updateSelectionUi();
    renderScore();
  });

  el('edOctDown').addEventListener('click', () => nudgePitch(-12));
  el('edSemiDown').addEventListener('click', () => nudgePitch(-1));
  el('edSemiUp').addEventListener('click', () => nudgePitch(1));
  el('edOctUp').addEventListener('click', () => nudgePitch(12));
  el('edStrUp').addEventListener('click', () => shiftString(-1));
  el('edStrDown').addEventListener('click', () => shiftString(1));
  el<HTMLInputElement>('edFret').addEventListener('change', (ev) => {
    if (!state.score || state.selIdx < 0) return;
    const n = state.score.tab_notes[state.selIdx];
    const f = clamp(
      Math.round(Number((ev.target as HTMLInputElement).value) || 0),
      0,
      state.score.max_fret,
    );
    pushUndo();
    n.fret = f;
    n.midi_pitch = state.score.open_midi[n.string_number - 1] + f;
    syncScoreViews();
  });
  el('edStartMinus').addEventListener('click', () => {
    if (!state.score || state.selIdx < 0) return;
    pushUndo();
    state.score.tab_notes[state.selIdx].tick = Math.max(
      0,
      state.score.tab_notes[state.selIdx].tick - 1,
    );
    syncScoreViews();
  });
  el('edStartPlus').addEventListener('click', () => {
    if (!state.score || state.selIdx < 0) return;
    pushUndo();
    state.score.tab_notes[state.selIdx].tick += 1;
    syncScoreViews();
  });
  el('edDurMinus').addEventListener('click', () => {
    if (!state.score || state.selIdx < 0) return;
    pushUndo();
    state.score.tab_notes[state.selIdx].duration_ticks = Math.max(
      1,
      state.score.tab_notes[state.selIdx].duration_ticks - 1,
    );
    syncScoreViews();
  });
  el('edDurPlus').addEventListener('click', () => {
    if (!state.score || state.selIdx < 0) return;
    pushUndo();
    state.score.tab_notes[state.selIdx].duration_ticks += 1;
    syncScoreViews();
  });
  el('edAdd').addEventListener('click', () => {
    if (!state.score) return;
    const tick = secToTick(state.score, getCurrentPlaybackSec());
    const sNum = Math.min(3, state.score.open_midi.length);
    const dup = state.score.tab_notes.findIndex(
      (n) => n.tick === tick && n.string_number === sNum,
    );
    if (dup >= 0) {
      state.selIdx = dup;
      updateSelectionUi();
      renderScore();
      return;
    }
    pushUndo();
    state.score.tab_notes.push({
      string_number: sNum,
      fret: 0,
      midi_pitch: state.score.open_midi[sNum - 1],
      tick,
      duration_ticks: state.score.divisions,
      velocity: 0.8,
    });
    state.selIdx = state.score.tab_notes.length - 1;
    syncScoreViews();
  });
  el('edDel').addEventListener('click', () => {
    if (!state.score || state.selIdx < 0) return;
    pushUndo();
    state.score.tab_notes.splice(state.selIdx, 1);
    state.selIdx = Math.min(state.selIdx, state.score.tab_notes.length - 1);
    syncScoreViews();
  });
  el('edUndo').addEventListener('click', () => {
    if (!state.score || !state.undoStack.length) return;
    state.redoStack.push(cloneTabs(state.score.tab_notes));
    state.score.tab_notes = state.undoStack.pop()!;
    state.selIdx = Math.min(state.selIdx, state.score.tab_notes.length - 1);
    syncScoreViews();
  });
  el('edRedo').addEventListener('click', () => {
    if (!state.score || !state.redoStack.length) return;
    state.undoStack.push(cloneTabs(state.score.tab_notes));
    state.score.tab_notes = state.redoStack.pop()!;
    state.selIdx = Math.min(state.selIdx, state.score.tab_notes.length - 1);
    syncScoreViews();
  });
  el('edAutoFret').addEventListener('click', () => void saveScore(true));
  el('edApplySave').addEventListener('click', () => void saveScore(false));
  el('edPlayEdited').addEventListener('click', playEdited);

  window.addEventListener('keydown', (ev) => {
    const target = ev.target as HTMLElement | null;
    const tag = target?.tagName;
    if (ev.key === 'Escape' && target?.closest('.drawer')) {
      if (state.view === 'home' && target.closest('#linkPanel')) {
        showLinkPanel(false);
        el('showLink').focus();
      } else {
        target.closest('.drawer')?.querySelector<HTMLButtonElement>('[data-close]')?.click();
      }
      return;
    }
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    const onInteractive = tag === 'BUTTON' || tag === 'A' || target?.getAttribute('role') === 'button';

    if (ev.key === 'Escape') {
      setDrawer('');
      setOptions(false);
      expandChart(false);
      return;
    }
    if (ev.key.toLowerCase() === 'm' && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
      ev.preventDefault();
      toggleMasterMute();
      return;
    }
    if (state.view !== 'score' && !['Space', 'BracketLeft', 'BracketRight'].includes(ev.code)) return;
    if (ev.code === 'Space') {
      if (onInteractive) return;
      ev.preventDefault();
      el('btnPlay').click();
    } else if (ev.key === 'ArrowLeft') {
      ev.preventDefault();
      stepNote(-1);
    } else if (ev.key === 'ArrowRight') {
      ev.preventDefault();
      stepNote(1);
    } else if (ev.key === 'ArrowUp') {
      ev.preventDefault();
      nudgePitch(ev.shiftKey ? 12 : 1);
    } else if (ev.key === 'ArrowDown') {
      ev.preventDefault();
      nudgePitch(ev.shiftKey ? -12 : -1);
    } else if (ev.key === '[') {
      el('btnLoopA').click();
    } else if (ev.key === ']') {
      el('btnLoopB').click();
    } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'z') {
      ev.preventDefault();
      if (ev.shiftKey) el('edRedo').click();
      else el('edUndo').click();
    } else if (ev.key === 'Delete' || ev.key === 'Backspace') {
      const isNoteHit = Boolean(target?.classList?.contains('vf-note-hit'));
      if (!onInteractive || isNoteHit) el('edDel').click();
    }
  });

  window.addEventListener('beforeunload', (ev) => {
    if (state.dirty) {
      ev.preventDefault();
      ev.returnValue = '';
    }
  });

  bindDragAndDrop();
}

async function boot(): Promise<void> {
  buildStemList();
  cacheMeterWidths();
  clearWaterfall();
  drawWaveform(undefined);
  setupResizeObservers();
  bindEvents();
  window.addEventListener('hashchange', restoreView);
  restoreView();
  loadMasterAudioPrefs();
  applyMasterVolume();
  pianoRoll.setMode(state.rollMode);
  pianoRoll.setCapo(state.capo);
  pianoRoll.setLookAheadSec(Number(el<HTMLSelectElement>('selRollLookahead').value) || 3);
  updateStemDetectionUi();
  pianoRoll.resize();
  pipelineViz.resize();
  updatePipelineVizMeta();
  updatePipelineViz(0, false);
  startTransport();
  await document.fonts.ready;
  await connectStudio();
}

async function connectStudio(): Promise<void> {
  const res = await apiFetch<ServerStatus>('/api/status').catch(() => null);
  if (!res?.ok || !res.data) {
    updateToolStatus(undefined);
    setNotice('Start the Overtone server for file analysis. Spotify links still open here.', 'warn', [],
      { label: 'Reconnect', onClick: () => void connectStudio() });
    return;
  }
  el('statusNotice').classList.add('hidden');
  try {
    await applyStatus(res.data);
    await fetchTracks();
  } catch {
    setNotice('Could not load the full session.', 'warn', [],
      { label: 'Reconnect', onClick: () => void connectStudio() });
  }
}

void boot();

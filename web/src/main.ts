import { apiFetch, clamp, formatTime, midiName, safeExternalHref } from './api';
import { renderVexScore, secToTick, tickToSec, type RenderedScoreMetrics } from './score';
import type {
  AnalysisSnapshot,
  DominantFreq,
  ScoreData,
  ScoreViewMode,
  ServerStatus,
  TabNote,
} from './types';

const STEMS = ['vocals', 'bass', 'drums', 'other'] as const;
const STEM_COLORS: Record<string, string> = {
  vocals: '#e5a93c',
  bass: '#c27b48',
  drums: '#cf564c',
  other: '#4cc38a',
};

const state = {
  sessionRev: -1,
  durationSec: 0,
  bpm: 120,
  stem: 'mix',
  scoreView: 'both' as ScoreViewMode,
  score: null as ScoreData | null,
  metrics: { measureWidth: 280, startX: 106, ticksPerMeasure: 16, totalMeasures: 1 } as RenderedScoreMetrics,
  selIdx: -1,
  dirty: false,
  undoStack: [] as TabNote[][],
  redoStack: [] as TabNote[][],
  loopA: null as number | null,
  loopB: null as number | null,
  loopOn: false,
  snapInFlight: false,
  lastSnapFetch: 0,
  peakHold: new Map<string, { val: number; time: number }>(),
  rafId: 0,
  synthTimers: [] as number[],
  editedPlaying: false,
  liveStream: null as MediaStream | null,
  liveCtx: null as AudioContext | null,
  liveRaf: 0,
  recActive: false,
  recChunks: [] as Float32Array[],
  recTotal: 0,
  recSr: 44100,
  recCtx: null as AudioContext | null,
  recStream: null as MediaStream | null,
  recTimerId: 0,
  recStartMs: 0,
  recRaf: 0,
};

function el<K extends HTMLElement>(id: string): K {
  return document.getElementById(id) as K;
}

const audioEl = el<HTMLAudioElement>('audioEl');
const wfCanvas = el<HTMLCanvasElement>('waterfall');
const oscCanvas = el<HTMLCanvasElement>('waveform');

function setupCanvasDpr(canvas: HTMLCanvasElement, cssW: number, cssH: number): CanvasRenderingContext2D {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  const ctx = canvas.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

function setNotice(text: string, tone: 'info' | 'ok' | 'warn' | 'err' = 'info', links?: Array<{ label: string; url: string }>): void {
  const box = el('statusNotice');
  box.className = `notice ${tone}`;
  el('noticeText').textContent = text;
  const actions = el('noticeActions');
  while (actions.firstChild) actions.removeChild(actions.firstChild);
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

function cloneTabs(arr: TabNote[]): TabNote[] {
  return arr.map((n) => ({ ...n }));
}

function buildStemList(): void {
  const host = el('stemsList');
  while (host.firstChild) host.removeChild(host.firstChild);
  for (const name of STEMS) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'stem-btn';
    btn.id = `stBtn-${name}`;
    btn.addEventListener('click', () => switchStem(name));

    const top = document.createElement('div');
    top.className = 'stem-top mono';
    const label = document.createElement('span');
    label.textContent = name[0].toUpperCase() + name.slice(1);
    const pct = document.createElement('span');
    pct.id = `stPct-${name}`;
    pct.textContent = '0%';
    top.append(label, pct);

    const meter = document.createElement('div');
    meter.className = 'meter';
    const fill = document.createElement('div');
    fill.className = 'meter-fill';
    fill.id = `stFill-${name}`;
    fill.style.background = STEM_COLORS[name];
    const peak = document.createElement('div');
    peak.className = 'meter-peak';
    peak.id = `stPeak-${name}`;
    meter.append(fill, peak);

    btn.append(top, meter);
    host.appendChild(btn);
  }
}

function drawThermal(norm: number): string {
  const v = clamp(norm, 0, 1);
  if (v < 0.35) {
    const k = v / 0.35;
    return `rgb(${(16 + k * 68) | 0},${(16 + k * 34) | 0},${(18 + k * 14) | 0})`;
  }
  if (v < 0.7) {
    const k = (v - 0.35) / 0.35;
    return `rgb(${(84 + k * 145) | 0},${(50 + k * 119) | 0},${(32 + k * 28) | 0})`;
  }
  const k = (v - 0.7) / 0.3;
  return `rgb(${(229 + k * 20) | 0},${(169 + k * 66) | 0},${(60 + k * 165) | 0})`;
}

function drawWaterfall(fftDb: number[] | undefined): void {
  if (!fftDb?.length) return;
  const cssW = wfCanvas.clientWidth || 760;
  const cssH = 200;
  const ctx = setupCanvasDpr(wfCanvas, cssW, cssH);
  ctx.drawImage(wfCanvas, 2, 0, wfCanvas.width - 2, wfCanvas.height, 0, 0, cssW - 2, cssH);
  const n = fftDb.length;
  for (let y = 0; y < cssH; y += 2) {
    const idx = Math.min(n - 1, Math.floor(((cssH - 1 - y) / cssH) * n));
    ctx.fillStyle = drawThermal((fftDb[idx] + 78) / 72);
    ctx.fillRect(cssW - 2, y, 2, 2);
  }
}

function drawWaveform(peaks: number[] | undefined): void {
  const cssW = oscCanvas.clientWidth || 760;
  const cssH = 84;
  const ctx = setupCanvasDpr(oscCanvas, cssW, cssH);
  ctx.fillStyle = '#101012';
  ctx.fillRect(0, 0, cssW, cssH);
  ctx.strokeStyle = 'rgba(237,237,237,0.08)';
  ctx.beginPath();
  ctx.moveTo(0, cssH / 2);
  ctx.lineTo(cssW, cssH / 2);
  ctx.stroke();
  if (!peaks?.length) return;
  ctx.strokeStyle = '#e5a93c';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  const denom = Math.max(1, peaks.length - 1);
  for (let i = 0; i < peaks.length; i++) {
    const x = (i / denom) * cssW;
    const y = cssH / 2 - clamp(peaks[i], -1, 1) * (cssH * 0.42);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function renderFreqRows(items: DominantFreq[]): void {
  const tbody = el('freqRows');
  while (tbody.firstChild) tbody.removeChild(tbody.firstChild);
  for (const df of items.slice(0, 5)) {
    const tr = document.createElement('tr');
    const c1 = document.createElement('td');
    c1.textContent = (Number(df.freq_hz) || 0).toFixed(1);
    const c2 = document.createElement('td');
    c2.textContent = df.note_name || '--';
    const c3 = document.createElement('td');
    const ce = Number(df.cents_error) || 0;
    c3.textContent = `${ce >= 0 ? '+' : ''}${ce.toFixed(1)}c`;
    const c4 = document.createElement('td');
    c4.className = 'num';
    c4.textContent = Number(df.db_fs).toFixed(1);
    tr.append(c1, c2, c3, c4);
    tbody.appendChild(tr);
  }
}

function applySnapshot(s: AnalysisSnapshot): void {
  if (s.track_title) el('trackTitle').textContent = s.track_title;
  if (s.tempo_bpm && s.tempo_bpm > 0) {
    state.bpm = s.tempo_bpm;
    el('bpm').textContent = s.tempo_bpm.toFixed(1);
  }
  el('keyName').textContent = s.key?.name ?? '--';
  el('chordName').textContent = s.chord?.symbol ?? 'N/C';
  if (s.reference_a4_hz) el('refA4').textContent = s.reference_a4_hz.toFixed(1);
  if (state.liveCtx || state.recActive) return;

  el('lvlDb').textContent = `${(s.db_fs ?? -96).toFixed(1)} dB`;
  drawWaterfall(s.spectrum?.fft_db);
  drawWaveform(s.waveform_peaks);
  if (s.decomposition) {
    const d = s.decomposition;
    const hp = Math.round((d.harmonic_ratio || 0) * 100);
    const pp = Math.round((d.percussive_ratio || 0) * 100);
    const np = Math.max(0, 100 - hp - pp);
    el('hpnH').style.width = `${hp}%`;
    el('hpnP').style.width = `${pp}%`;
    el('hpnN').style.width = `${np}%`;
    el('hpnText').textContent = `H ${hp}% · P ${pp}% · N ${np}%`;
    el('flatBadge').textContent = (d.spectral_flatness || 0).toFixed(2);
    const now = performance.now();
    for (const st of d.stems || []) {
      const ratio = clamp(st.energy_ratio || 0, 0, 1);
      const pctEl = document.getElementById(`stPct-${st.name}`);
      const fillEl = document.getElementById(`stFill-${st.name}`);
      const peakEl = document.getElementById(`stPeak-${st.name}`);
      if (pctEl) pctEl.textContent = `${Math.round(ratio * 100)}%`;
      if (fillEl) fillEl.style.transform = `scaleX(${ratio.toFixed(3)})`;
      if (peakEl) {
        const prev = state.peakHold.get(st.name);
        const nextVal = !prev || ratio >= prev.val || now - prev.time > 900 ? ratio : prev.val;
        const nextTime = !prev || ratio >= prev.val ? now : prev.time;
        state.peakHold.set(st.name, { val: nextVal, time: nextTime });
        const width = peakEl.parentElement?.clientWidth || 120;
        peakEl.style.transform = `translateX(${Math.round(nextVal * width)}px)`;
      }
    }
  }
  renderFreqRows(s.dominant_freqs ?? []);
  const notes = el('activeNotes');
  while (notes.firstChild) notes.removeChild(notes.firstChild);
  for (const n of (s.active_notes ?? []).filter((x) => x.is_active_now).slice(0, 8)) {
    const chip = document.createElement('span');
    chip.className = 'note-chip';
    chip.textContent = `${n.note_name} ${Math.round(n.freq_hz)}Hz`;
    notes.appendChild(chip);
  }
}

function updateSelectionUi(): void {
  const has = Boolean(state.score && state.selIdx >= 0 && state.selIdx < state.score.tab_notes.length);
  for (const id of [
    'edOctDown', 'edSemiDown', 'edSemiUp', 'edOctUp',
    'edStrUp', 'edStrDown', 'edStartMinus', 'edStartPlus',
    'edDurMinus', 'edDurPlus', 'edDel', 'edFret',
  ]) {
    el<HTMLButtonElement | HTMLInputElement>(id).disabled = !has;
  }
  el<HTMLButtonElement>('edUndo').disabled = state.undoStack.length === 0;
  el<HTMLButtonElement>('edRedo').disabled = state.redoStack.length === 0;
  if (!has || !state.score) {
    el('selInfo').textContent = 'Select a note';
    return;
  }
  const n = state.score.tab_notes[state.selIdx];
  el('selInfo').textContent = `S${n.string_number} F${n.fret} · ${midiName(n.midi_pitch)} · ${tickToSec(state.score, n.tick).toFixed(2)}s`;
  el<HTMLInputElement>('edFret').value = String(n.fret);
}

function renderScore(): void {
  const host = el('vexScore');
  const wrap = el('scoreWrap');
  wrap.classList.toggle('hidden', state.scoreView === 'hidden');
  if (!state.score || state.scoreView === 'hidden') return;
  state.metrics = renderVexScore(host, state.score, state.scoreView, state.selIdx, (idx) => {
    state.selIdx = idx;
    updateSelectionUi();
    renderScore();
    if (state.score) seekTo(tickToSec(state.score, state.score.tab_notes[idx].tick));
  });
  updatePlayhead(audioEl.currentTime || 0);
}

function updatePlayhead(sec: number): void {
  if (!state.score || state.scoreView === 'hidden') return;
  const tick = secToTick(state.score, sec);
  const m = Math.floor(tick / state.metrics.ticksPerMeasure);
  const localFrac = (tick % state.metrics.ticksPerMeasure) / state.metrics.ticksPerMeasure;
  const x = state.metrics.startX + (m + localFrac) * state.metrics.measureWidth;
  el('scorePlayhead').style.transform = `translateX(${Math.round(x)}px)`;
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

function nudgePitch(delta: number): void {
  if (!state.score || state.selIdx < 0) return;
  const n = state.score.tab_notes[state.selIdx];
  const open = state.score.open_midi[n.string_number - 1];
  const nextFret = clamp(n.fret + delta, 0, state.score.max_fret);
  if (nextFret === n.fret) return;
  pushUndo();
  n.fret = nextFret;
  n.midi_pitch = open + nextFret;
  setDirty(true);
  updateSelectionUi();
  renderScore();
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
  setDirty(true);
  updateSelectionUi();
  renderScore();
}

function seekTo(sec: number): void {
  const clamped = state.durationSec > 0 ? clamp(sec, 0, state.durationSec) : Math.max(0, sec);
  try {
    audioEl.currentTime = clamped;
  } catch {
    // Ignore before metadata loads.
  }
  el('timeCur').textContent = formatTime(clamped);
  if (state.durationSec > 0) {
    el<HTMLInputElement>('scrubber').value = String(Math.round((clamped / state.durationSec) * 1000));
  }
  updatePlayhead(clamped);
  void fetchSnapshot(clamped);
}

function switchStem(stem: string): void {
  state.stem = stem;
  document.querySelectorAll('#stemSwitcher button').forEach((b) => {
    b.classList.toggle('is-active', (b as HTMLButtonElement).dataset.stem === stem);
  });
  for (const name of STEMS) {
    document.getElementById(`stBtn-${name}`)?.classList.toggle('is-active', name === stem);
  }
  const prevTime = Number.isFinite(audioEl.currentTime) ? audioEl.currentTime : 0;
  const wasPlaying = !audioEl.paused;
  audioEl.src = `/api/audio?stem=${encodeURIComponent(stem)}&g=${state.sessionRev}`;
  audioEl.addEventListener(
    'loadedmetadata',
    () => {
      try {
        audioEl.currentTime = prevTime;
      } catch {
        // Ignore invalid seek on fresh load.
      }
      if (wasPlaying) void audioEl.play();
    },
    { once: true },
  );
  audioEl.load();
}

async function fetchSnapshot(sec: number): Promise<void> {
  const now = performance.now();
  if (state.snapInFlight || now - state.lastSnapFetch < 80) return;
  state.snapInFlight = true;
  state.lastSnapFetch = now;
  try {
    const res = await apiFetch<AnalysisSnapshot>(`/api/snapshot?t=${Math.max(0, sec).toFixed(3)}`);
    if (res.ok && res.data) applySnapshot(res.data);
  } finally {
    state.snapInFlight = false;
  }
}

async function fetchScore(): Promise<void> {
  const res = await apiFetch<ScoreData>('/api/score');
  if (!res.ok || !res.data) {
    setNotice(res.error || 'Could not load score.', 'warn');
    return;
  }
  state.score = res.data;
  state.selIdx = -1;
  state.undoStack = [];
  state.redoStack = [];
  setDirty(false);
  el('scoreTitle').textContent = `${res.data.title || 'Score'} (${res.data.tuning_name || 'Standard'})`;
  updateSelectionUi();
  renderScore();
}

async function applyStatus(st: ServerStatus): Promise<void> {
  const changed = st.session_rev !== state.sessionRev;
  state.sessionRev = st.session_rev;
  state.durationSec = st.duration_sec;
  state.bpm = st.bpm;
  el('trackTitle').textContent = st.track_title;
  el('timeTot').textContent = formatTime(st.duration_sec);
  el('bpm').textContent = st.bpm.toFixed(1);
  el<HTMLSelectElement>('selInstrument').value = st.instrument;
  el<HTMLSelectElement>('selSeparator').value = st.separator;
  el<HTMLSelectElement>('selTranscriber').value = st.transcriber;
  el('statusFoot').textContent = `${st.sample_rate} Hz · rev ${st.session_rev}`;
  if (changed) {
    audioEl.src = `/api/audio?stem=${encodeURIComponent(state.stem)}&g=${state.sessionRev}`;
    audioEl.load();
    await Promise.all([fetchScore(), fetchSnapshot(0)]);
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
  setDirty(false, true);
  renderScore();
  setNotice(resolveTab ? 'Auto-fret voicing saved.' : 'Changes saved.', 'ok');
}

function stopLive(): void {
  if (state.liveRaf) cancelAnimationFrame(state.liveRaf);
  state.liveRaf = 0;
  state.liveStream?.getTracks().forEach((t) => t.stop());
  void state.liveCtx?.close();
  state.liveStream = null;
  state.liveCtx = null;
  el('btnMic').textContent = 'Live mic';
  el('btnTabAudio').textContent = 'Tab audio';
  el('modeBadge').textContent = 'Track';
}

async function startLive(mode: 'mic' | 'tab'): Promise<void> {
  const already = Boolean(state.liveCtx);
  stopLive();
  if (already) return;
  try {
    const stream =
      mode === 'mic'
        ? await navigator.mediaDevices.getUserMedia({ audio: true })
        : await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true });
    if (mode === 'tab') stream.getVideoTracks().forEach((t) => t.stop());
    const ctx = new AudioContext();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 2048;
    ctx.createMediaStreamSource(stream).connect(analyser);
    state.liveStream = stream;
    state.liveCtx = ctx;
    el('modeBadge').textContent = mode === 'mic' ? 'Live mic' : 'Tab audio';
    el(mode === 'mic' ? 'btnMic' : 'btnTabAudio').textContent = 'Stop';
    const td = new Float32Array(2048);
    const fd = new Float32Array(analyser.frequencyBinCount);
    const tick = () => {
      if (!state.liveCtx) return;
      analyser.getFloatTimeDomainData(td);
      analyser.getFloatFrequencyData(fd);
      const bands: number[] = [];
      for (let i = 0; i < 48; i++) {
        const hz = 40 * Math.pow(8000 / 40, i / 47);
        const k = Math.min(fd.length - 1, Math.max(1, Math.round(hz / (ctx.sampleRate / 2048))));
        bands.push(Math.max(-96, fd[k]));
      }
      drawWaterfall(bands);
      const peaks = Array.from({ length: 96 }, (_, i) => td[Math.floor((i * td.length) / 96)]);
      drawWaveform(peaks);
      state.liveRaf = requestAnimationFrame(tick);
    };
    tick();
  } catch (err) {
    setNotice(`Capture unavailable: ${(err as Error).message}`, 'warn');
  }
}

function encodeWavPcm16(chunks: Float32Array[], totalSamples: number, sr: number): Blob {
  const buf = new ArrayBuffer(44 + totalSamples * 2);
  const view = new DataView(buf);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + totalSamples * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sr, true);
  view.setUint32(28, sr * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, totalSamples * 2, true);
  let off = 44;
  let written = 0;
  for (const ch of chunks) {
    for (let i = 0; i < ch.length && written < totalSamples; i++, written++, off += 2) {
      const s = clamp(ch[i], -1, 1);
      view.setInt16(off, s < 0 ? s * 32768 : s * 32767, true);
    }
  }
  return new Blob([buf], { type: 'audio/wav' });
}

async function uploadBlob(blob: Blob, filename: string): Promise<void> {
  const params = new URLSearchParams({
    filename,
    instrument: el<HTMLSelectElement>('selInstrument').value,
    sep: el<HTMLSelectElement>('selSeparator').value,
    transcribe: el<HTMLSelectElement>('selTranscriber').value,
  });
  setNotice(`Analyzing ${filename}…`, 'info');
  const res = await apiFetch<ServerStatus>(`/api/upload?${params.toString()}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: blob,
  });
  if (!res.ok || !res.data) {
    setNotice(res.error || `Upload failed (HTTP ${res.status}).`, 'err');
    return;
  }
  await applyStatus(res.data);
  setNotice(`Loaded ${filename}.`, 'ok');
}

async function toggleRecord(): Promise<void> {
  if (state.recActive) {
    state.recActive = false;
    if (state.recTimerId) clearInterval(state.recTimerId);
    if (state.recRaf) cancelAnimationFrame(state.recRaf);
    state.recStream?.getTracks().forEach((t) => t.stop());
    await state.recCtx?.close();
    el('btnRecord').textContent = 'Record clip';
    el('recTimer').classList.add('hidden');
    if (state.recTotal > state.recSr * 0.1) {
      const blob = encodeWavPcm16(state.recChunks, state.recTotal, state.recSr);
      state.recChunks = [];
      state.recTotal = 0;
      await uploadBlob(blob, 'recording.wav');
    }
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    state.recChunks = [];
    state.recTotal = 0;
    state.recSr = ctx.sampleRate;
    state.recCtx = ctx;
    state.recStream = stream;
    state.recActive = true;
    state.recStartMs = performance.now();
    proc.onaudioprocess = (ev) => {
      if (!state.recActive) return;
      const copy = new Float32Array(ev.inputBuffer.getChannelData(0));
      state.recChunks.push(copy);
      state.recTotal += copy.length;
    };
    src.connect(proc);
    proc.connect(ctx.destination);
    el('btnRecord').textContent = 'Stop and analyze';
    el('recTimer').classList.remove('hidden');
    state.recTimerId = window.setInterval(() => {
      el('recTimer').textContent = formatTime((performance.now() - state.recStartMs) / 1000);
    }, 100);
  } catch (err) {
    setNotice(`Microphone unavailable: ${(err as Error).message}`, 'err');
  }
}

function stopEdited(): void {
  for (const id of state.synthTimers) clearTimeout(id);
  state.synthTimers = [];
  state.editedPlaying = false;
  el('edPlayEdited').textContent = 'Play edited';
}

function playEdited(): void {
  if (state.editedPlaying) {
    stopEdited();
    return;
  }
  if (!state.score?.tab_notes.length) return;
  audioEl.pause();
  const ctx = new AudioContext();
  const base = ctx.currentTime + 0.05;
  const startSec = audioEl.currentTime || 0;
  state.editedPlaying = true;
  el('edPlayEdited').textContent = 'Stop edited';
  const sorted = state.score.tab_notes.slice().sort((a, b) => a.tick - b.tick);
  let maxEnd = 0;
  for (const n of sorted) {
    const t0 = tickToSec(state.score, n.tick);
    const dur = Math.max(0.15, tickToSec(state.score, n.tick + n.duration_ticks) - t0);
    if (t0 + dur < startSec) continue;
    const rel = Math.max(0, t0 - startSec);
    maxEnd = Math.max(maxEnd, rel + dur);
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.value = 440 * Math.pow(2, (n.midi_pitch - 69) / 12);
    g.gain.setValueAtTime(0.0001, base + rel);
    g.gain.linearRampToValueAtTime(clamp(n.velocity * 0.25, 0.05, 0.28), base + rel + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, base + rel + dur);
    osc.connect(g);
    g.connect(ctx.destination);
    osc.start(base + rel);
    osc.stop(base + rel + dur + 0.02);
    state.synthTimers.push(window.setTimeout(() => updatePlayhead(t0), Math.round(rel * 1000)));
  }
  state.synthTimers.push(
    window.setTimeout(() => {
      stopEdited();
      void ctx.close();
    }, Math.round((maxEnd + 0.2) * 1000)),
  );
}

function startTransport(): void {
  if (state.rafId) cancelAnimationFrame(state.rafId);
  const loop = () => {
    if (!audioEl.paused) {
      let t = audioEl.currentTime || 0;
      if (state.loopOn && state.loopA !== null && state.loopB !== null && t >= state.loopB) {
        audioEl.currentTime = state.loopA;
        t = state.loopA;
      }
      el('timeCur').textContent = formatTime(t);
      if (state.durationSec > 0) {
        el<HTMLInputElement>('scrubber').value = String(Math.round(clamp(t / state.durationSec, 0, 1) * 1000));
      }
      updatePlayhead(t);
      void fetchSnapshot(t);
    }
    state.rafId = requestAnimationFrame(loop);
  };
  state.rafId = requestAnimationFrame(loop);
}

function updateLoop(): void {
  const parts: string[] = [];
  if (state.loopA !== null) parts.push(`A ${formatTime(state.loopA)}`);
  if (state.loopB !== null) parts.push(`B ${formatTime(state.loopB)}`);
  el('loopInfo').textContent = parts.join(' – ');
  const band = el('loopBand');
  if (state.durationSec > 0 && state.loopA !== null && state.loopB !== null && state.loopB > state.loopA) {
    band.style.left = `${(state.loopA / state.durationSec) * 100}%`;
    band.style.width = `${((state.loopB - state.loopA) / state.durationSec) * 100}%`;
    band.classList.remove('hidden');
  } else {
    band.classList.add('hidden');
  }
}

function bindEvents(): void {
  el('noticeDismiss').addEventListener('click', () => el('statusNotice').classList.add('hidden'));
  el('btnUpload').addEventListener('click', () => el<HTMLInputElement>('fileInput').click());
  el<HTMLInputElement>('fileInput').addEventListener('change', (ev) => {
    const file = (ev.target as HTMLInputElement).files?.[0];
    if (file) void uploadBlob(file, file.name);
  });
  el('btnRecord').addEventListener('click', () => void toggleRecord());
  el('btnMic').addEventListener('click', () => void startLive('mic'));
  el('btnTabAudio').addEventListener('click', () => void startLive('tab'));
  el('btnReanalyze').addEventListener('click', async () => {
    setNotice('Re-analyzing track…', 'info');
    const res = await apiFetch<ServerStatus>('/api/reanalyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        instrument: el<HTMLSelectElement>('selInstrument').value,
        separator: el<HTMLSelectElement>('selSeparator').value,
        transcriber: el<HTMLSelectElement>('selTranscriber').value,
      }),
    });
    if (res.ok && res.data) {
      await applyStatus(res.data);
      setNotice('Analysis updated.', 'ok');
    } else {
      setNotice(res.error || 'Re-analysis failed.', 'err');
    }
  });

  el<HTMLFormElement>('urlForm').addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const input = el<HTMLInputElement>('urlInput').value.trim();
    if (!input) return;
    setNotice('Checking source…', 'info');
    const res = await apiFetch<{
      kind?: string;
      message?: string;
      official_url?: string;
      search_links?: Array<{ label: string; url: string }>;
      session_rev?: number;
      track_title?: string;
      duration_sec?: number;
      sample_rate?: number;
      bpm?: number;
      instrument?: string;
      separator?: string;
      transcriber?: string;
    }>('/api/import-url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        input,
        confirm_rights: el<HTMLInputElement>('chkRights').checked,
        instrument: el<HTMLSelectElement>('selInstrument').value,
        separator: el<HTMLSelectElement>('selSeparator').value,
        transcriber: el<HTMLSelectElement>('selTranscriber').value,
      }),
    });
    const d = res.data;
    if (res.ok && d && typeof d.session_rev === 'number') {
      await applyStatus(d as ServerStatus);
      setNotice(`Imported ${d.track_title ?? 'track'}.`, 'ok');
      return;
    }
    const links: Array<{ label: string; url: string }> = [];
    if (d?.official_url) links.push({ label: 'Open link', url: d.official_url });
    if (d?.search_links) links.push(...d.search_links);
    setNotice(d?.message || res.error || 'Source unavailable.', res.ok ? 'info' : 'warn', links);
  });

  el('btnPlay').addEventListener('click', () => {
    if (audioEl.paused) void audioEl.play();
    else audioEl.pause();
  });
  audioEl.addEventListener('play', () => { el('btnPlay').textContent = 'Pause'; });
  audioEl.addEventListener('pause', () => { el('btnPlay').textContent = 'Play'; });
  el('btnRestart').addEventListener('click', () => {
    seekTo(state.loopOn && state.loopA !== null ? state.loopA : 0);
    void audioEl.play();
  });
  el<HTMLSelectElement>('selSpeed').addEventListener('change', (ev) => {
    audioEl.playbackRate = parseFloat((ev.target as HTMLSelectElement).value) || 1;
  });
  el<HTMLInputElement>('scrubber').addEventListener('change', (ev) => {
    if (state.durationSec > 0) {
      seekTo((parseFloat((ev.target as HTMLInputElement).value) / 1000) * state.durationSec);
    }
  });
  document.querySelectorAll('#stemSwitcher button').forEach((b) => {
    b.addEventListener('click', () => switchStem((b as HTMLButtonElement).dataset.stem || 'mix'));
  });
  el('btnLoopA').addEventListener('click', () => { state.loopA = audioEl.currentTime || 0; updateLoop(); });
  el('btnLoopB').addEventListener('click', () => {
    state.loopB = audioEl.currentTime || 0;
    if (state.loopA !== null && state.loopB > state.loopA) state.loopOn = true;
    updateLoop();
  });
  el('btnLoopToggle').addEventListener('click', () => { state.loopOn = !state.loopOn; updateLoop(); });
  el('btnLoopClear').addEventListener('click', () => {
    state.loopA = null;
    state.loopB = null;
    state.loopOn = false;
    updateLoop();
  });

  document.querySelectorAll('#viewSwitcher button').forEach((b) => {
    b.addEventListener('click', () => {
      state.scoreView = ((b as HTMLButtonElement).dataset.view || 'both') as ScoreViewMode;
      document.querySelectorAll('#viewSwitcher button').forEach((x) => x.classList.toggle('is-active', x === b));
      renderScore();
    });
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
    const f = clamp(Math.round(Number((ev.target as HTMLInputElement).value) || 0), 0, state.score.max_fret);
    pushUndo();
    n.fret = f;
    n.midi_pitch = state.score.open_midi[n.string_number - 1] + f;
    setDirty(true);
    updateSelectionUi();
    renderScore();
  });
  el('edStartMinus').addEventListener('click', () => {
    if (!state.score || state.selIdx < 0) return;
    pushUndo();
    state.score.tab_notes[state.selIdx].tick = Math.max(0, state.score.tab_notes[state.selIdx].tick - 1);
    setDirty(true);
    renderScore();
  });
  el('edStartPlus').addEventListener('click', () => {
    if (!state.score || state.selIdx < 0) return;
    pushUndo();
    state.score.tab_notes[state.selIdx].tick += 1;
    setDirty(true);
    renderScore();
  });
  el('edDurMinus').addEventListener('click', () => {
    if (!state.score || state.selIdx < 0) return;
    pushUndo();
    state.score.tab_notes[state.selIdx].duration_ticks = Math.max(1, state.score.tab_notes[state.selIdx].duration_ticks - 1);
    setDirty(true);
    renderScore();
  });
  el('edDurPlus').addEventListener('click', () => {
    if (!state.score || state.selIdx < 0) return;
    pushUndo();
    state.score.tab_notes[state.selIdx].duration_ticks += 1;
    setDirty(true);
    renderScore();
  });
  el('edAdd').addEventListener('click', () => {
    if (!state.score) return;
    const tick = secToTick(state.score, audioEl.currentTime || 0);
    const sNum = Math.min(3, state.score.open_midi.length);
    const dup = state.score.tab_notes.findIndex((n) => n.tick === tick && n.string_number === sNum);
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
    setDirty(true);
    updateSelectionUi();
    renderScore();
  });
  el('edDel').addEventListener('click', () => {
    if (!state.score || state.selIdx < 0) return;
    pushUndo();
    state.score.tab_notes.splice(state.selIdx, 1);
    state.selIdx = Math.min(state.selIdx, state.score.tab_notes.length - 1);
    setDirty(true);
    updateSelectionUi();
    renderScore();
  });
  el('edUndo').addEventListener('click', () => {
    if (!state.score || !state.undoStack.length) return;
    state.redoStack.push(cloneTabs(state.score.tab_notes));
    state.score.tab_notes = state.undoStack.pop()!;
    setDirty(true);
    updateSelectionUi();
    renderScore();
  });
  el('edRedo').addEventListener('click', () => {
    if (!state.score || !state.redoStack.length) return;
    state.undoStack.push(cloneTabs(state.score.tab_notes));
    state.score.tab_notes = state.redoStack.pop()!;
    setDirty(true);
    updateSelectionUi();
    renderScore();
  });
  el('edAutoFret').addEventListener('click', () => void saveScore(true));
  el('edApplySave').addEventListener('click', () => void saveScore(false));
  el('edPlayEdited').addEventListener('click', playEdited);

  window.addEventListener('keydown', (ev) => {
    const tag = (ev.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (ev.code === 'Space') {
      ev.preventDefault();
      el('btnPlay').click();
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
      el('edUndo').click();
    } else if (ev.key === 'Delete' || ev.key === 'Backspace') {
      el('edDel').click();
    }
  });

  window.addEventListener('beforeunload', (ev) => {
    if (state.dirty) {
      ev.preventDefault();
      ev.returnValue = '';
    }
  });
}

async function boot(): Promise<void> {
  buildStemList();
  bindEvents();
  startTransport();
  await document.fonts.ready;
  const res = await apiFetch<ServerStatus>('/api/status');
  if (res.ok && res.data) await applyStatus(res.data);
  else setNotice('Could not reach local Overtone server.', 'err');
}

void boot();

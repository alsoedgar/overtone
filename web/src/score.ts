import {
  Accidental,
  Beam,
  Formatter,
  Renderer,
  Stave,
  StaveNote,
  TabNote as VfTabNote,
  TabStave,
  Voice,
} from 'vexflow';
import type { ScoreData, ScoreViewMode, TabNote } from './types';

const SHARP_KEYS = ['c', 'c#', 'd', 'd#', 'e', 'f', 'f#', 'g', 'g#', 'a', 'a#', 'b'];
const FLAT_KEYS = ['c', 'db', 'd', 'eb', 'e', 'f', 'gb', 'g', 'ab', 'a', 'bb', 'b'];

const FIFTHS_TO_MAJOR_KEY: Record<number, string> = {
  '-7': 'Cb', '-6': 'Gb', '-5': 'Db', '-4': 'Ab', '-3': 'Eb', '-2': 'Bb',
  '-1': 'F', '0': 'C', '1': 'G', '2': 'D', '3': 'A', '4': 'E',
  '5': 'B', '6': 'F#', '7': 'C#',
};

export function tickToSec(score: ScoreData, tick: number): number {
  const t = Math.max(0, Number(tick) || 0);
  const div = Math.max(1, score.divisions || 4);
  const bpm = score.tempo_bpm > 0 ? score.tempo_bpm : 120;
  const beatDur = 60 / bpm;
  const beats = score.beats_sec;
  const beat = t / div;
  if (!beats || beats.length < 2) return beat * beatDur;
  if (beat <= 0) return Math.max(0, beats[0] + beat * beatDur);
  const last = beats.length - 1;
  if (beat >= last) return Math.max(0, beats[last] + (beat - last) * beatDur);
  const idx = Math.floor(beat);
  return Math.max(0, beats[idx] + (beat - idx) * (beats[idx + 1] - beats[idx]));
}

export function secToTick(score: ScoreData, sec: number): number {
  const s = Math.max(0, Number(sec) || 0);
  const div = Math.max(1, score.divisions || 4);
  const bpm = score.tempo_bpm > 0 ? score.tempo_bpm : 120;
  const beatDur = 60 / bpm;
  const beats = score.beats_sec;
  if (!beats || beats.length < 2) return Math.max(0, Math.round(s * (div / beatDur)));
  let beat = 0;
  if (s <= beats[0]) beat = (s - beats[0]) / beatDur;
  else if (s >= beats[beats.length - 1]) {
    beat = beats.length - 1 + (s - beats[beats.length - 1]) / beatDur;
  } else {
    let lo = 0;
    let hi = beats.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (beats[mid] <= s) lo = mid;
      else hi = mid;
    }
    const seg = beats[lo + 1] - beats[lo];
    beat = seg > 1e-9 ? lo + (s - beats[lo]) / seg : lo;
  }
  return Math.max(0, Math.round(beat * div));
}

function durationCode(ticks: number, divisions: number): string {
  const ratio = ticks / Math.max(1, divisions);
  if (ratio >= 3.5) return 'w';
  if (ratio >= 1.75) return 'h';
  if (ratio >= 0.85) return 'q';
  if (ratio >= 0.4) return '8';
  return '16';
}

function midiToVfKey(midi: number, useFlats: boolean): { key: string; acc?: string } {
  const pc = ((midi % 12) + 12) % 12;
  const oct = Math.floor(midi / 12) - 1;
  const name = useFlats ? FLAT_KEYS[pc] : SHARP_KEYS[pc];
  const acc = name.length > 1 ? name[1] : undefined;
  return { key: `${name}/${oct}`, acc };
}

export interface RenderedScoreMetrics {
  measureWidth: number;
  startX: number;
  ticksPerMeasure: number;
  totalMeasures: number;
}

export function renderVexScore(
  container: HTMLElement,
  score: ScoreData,
  view: ScoreViewMode,
  selectedIdx: number,
  onSelect: (index: number) => void,
): RenderedScoreMetrics {
  while (container.firstChild) container.removeChild(container.firstChild);
  if (view === 'hidden') {
    return { measureWidth: 280, startX: 20, ticksPerMeasure: 16, totalMeasures: 1 };
  }

  const div = Math.max(1, score.divisions || 4);
  const beats = Math.max(1, score.beats_per_measure || 4);
  const beatType = Math.max(1, score.beat_type || 4);
  const measTicks = Math.max(1, Math.round((beats * 4 * div) / beatType));
  const totalMeasures = Math.max(1, Math.ceil(score.total_ticks / measTicks));
  const measureWidth = 280;
  const firstExtra = 90;
  const startX = 16;
  const totalWidth = startX + firstExtra + totalMeasures * measureWidth + 24;
  const height = view === 'both' ? 290 : 165;

  const renderer = new Renderer(container as HTMLDivElement, Renderer.Backends.SVG);
  renderer.resize(totalWidth, height);
  const ctx = renderer.getContext();
  ctx.setFont('IBM Plex Sans', 11);

  const isBass = (score.open_midi[0] ?? 64) < 52;
  const fifths = Math.max(-7, Math.min(7, Math.round(score.key?.fifths ?? 0)));
  const useFlats = fifths < 0;
  const keySpec = FIFTHS_TO_MAJOR_KEY[fifths] ?? 'C';
  const showSheet = view === 'both' || view === 'sheet';
  const showTab = view === 'both' || view === 'tab';
  const tabY = showSheet ? 148 : 26;

  // Group tab notes by measure with their original indices intact.
  const byMeasure = new Map<number, Array<{ idx: number; note: TabNote }>>();
  score.tab_notes.forEach((note, idx) => {
    const m = Math.max(0, Math.floor(note.tick / measTicks));
    const list = byMeasure.get(m);
    if (list) list.push({ idx, note });
    else byMeasure.set(m, [{ idx, note }]);
  });

  for (let m = 0; m < totalMeasures; m++) {
    const mw = m === 0 ? measureWidth + firstExtra : measureWidth;
    const x = startX + (m === 0 ? 0 : firstExtra + m * measureWidth);
    const entries = (byMeasure.get(m) ?? []).slice().sort((a, b) => a.note.tick - b.note.tick);

    const stave = showSheet ? new Stave(x, 22, mw) : null;
    const tabStave = showTab
      ? new TabStave(x, tabY, mw, { numLines: Math.max(4, score.open_midi.length) })
      : null;

    if (stave) {
      if (m === 0) {
        stave.addClef(isBass ? 'bass' : 'treble');
        stave.addKeySignature(keySpec);
        stave.addTimeSignature(`${beats}/${beatType}`);
      }
      stave.setMeasure(m + 1);
      stave.setContext(ctx).draw();
    }
    if (tabStave) {
      if (m === 0) tabStave.addClef('tab');
      tabStave.setContext(ctx).draw();
    }

    if (!entries.length) continue;

    // Group simultaneous notes by tick.
    const groups: Array<Array<{ idx: number; note: TabNote }>> = [];
    for (const item of entries) {
      const prev = groups[groups.length - 1];
      if (prev && prev[0].note.tick === item.note.tick) prev.push(item);
      else groups.push([item]);
    }

    const vfNotes: StaveNote[] = [];
    const vfTabs: VfTabNote[] = [];
    const groupIndices: number[][] = [];
    for (const g of groups) {
      const dur = durationCode(g[0].note.duration_ticks, div);
      groupIndices.push(g.map((e) => e.idx));
      if (stave) {
        const keys: string[] = [];
        const accs: Array<string | undefined> = [];
        for (const e of g) {
          const writtenMidi = isBass ? e.note.midi_pitch : e.note.midi_pitch + 12;
          const mapped = midiToVfKey(writtenMidi, useFlats);
          keys.push(mapped.key);
          accs.push(mapped.acc);
        }
        const sn = new StaveNote({
          clef: isBass ? 'bass' : 'treble',
          keys,
          duration: dur,
        });
        accs.forEach((a, i) => {
          if (a) sn.addModifier(new Accidental(a), i);
        });
        vfNotes.push(sn);
      }
      if (tabStave) {
        vfTabs.push(
          new VfTabNote({
            positions: g.map((e) => ({
              str: e.note.string_number,
              fret: String(e.note.fret),
            })),
            duration: dur,
          }),
        );
      }
    }

    const voices: Voice[] = [];
    const fmt = new Formatter();
    if (stave && vfNotes.length) {
      const v = new Voice({ numBeats: beats, beatValue: beatType }).setStrict(false);
      v.addTickables(vfNotes);
      voices.push(v);
      fmt.joinVoices([v]);
    }
    if (tabStave && vfTabs.length) {
      const tv = new Voice({ numBeats: beats, beatValue: beatType }).setStrict(false);
      tv.addTickables(vfTabs);
      voices.push(tv);
      fmt.joinVoices([tv]);
    }
    if (voices.length) {
      fmt.format(voices, Math.max(80, mw - (m === 0 ? 115 : 28)));
      const beams = stave && vfNotes.length ? Beam.generateBeams(vfNotes) : [];
      for (const v of voices) {
        if (stave && vfNotes.length && v.getTickables()[0] instanceof StaveNote) {
          v.draw(ctx, stave);
        } else if (tabStave) {
          v.draw(ctx, tabStave);
        }
      }
      for (const beam of beams) beam.setContext(ctx).draw();

      const wireHits = (items: Array<{ getSVGElement?: () => SVGElement | undefined }>) => {
        items.forEach((item, gi) => {
          const el = item.getSVGElement?.();
          if (!el) return;
          const idxs = groupIndices[gi];
          el.classList.add('vf-note-hit');
          if (idxs.includes(selectedIdx)) el.classList.add('is-sel');
          el.setAttribute('tabindex', '0');
          el.setAttribute('role', 'button');
          const primary = score.tab_notes[idxs[0]];
          el.setAttribute(
            'aria-label',
            `String ${primary.string_number}, fret ${primary.fret}, tick ${primary.tick}`,
          );
          el.addEventListener('click', (ev) => {
            ev.stopPropagation();
            onSelect(idxs[0]);
          });
          el.addEventListener('keydown', (ev) => {
            if (ev.key === 'Enter' || ev.key === ' ') {
              ev.preventDefault();
              onSelect(idxs[0]);
            }
          });
        });
      };
      wireHits(vfNotes);
      wireHits(vfTabs);
    }
  }

  return {
    measureWidth,
    startX: startX + firstExtra,
    ticksPerMeasure: measTicks,
    totalMeasures,
  };
}

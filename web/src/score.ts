import {
  Accidental,
  Annotation,
  AnnotationHorizontalJustify,
  AnnotationVerticalJustify,
  Beam,
  Bend,
  type BendPhrase,
  Formatter,
  Renderer,
  Stave,
  StaveConnector,
  StaveNote,
  TabNote as VfTabNote,
  TabStave,
  Voice,
} from 'vexflow';
import { resolveNoteBends, summarizeBend, type RenderedScoreMetrics } from './scoreTiming';
import type { ScoreData, ScoreViewMode, TabNote } from './types';

const SHARP_KEYS = ['c', 'c#', 'd', 'd#', 'e', 'f', 'f#', 'g', 'g#', 'a', 'a#', 'b'];
const FLAT_KEYS = ['c', 'db', 'd', 'eb', 'e', 'f', 'gb', 'g', 'ab', 'a', 'bb', 'b'];

const FIFTHS_TO_MAJOR_KEY: Record<number, string> = {
  '-7': 'Cb', '-6': 'Gb', '-5': 'Db', '-4': 'Ab', '-3': 'Eb', '-2': 'Bb',
  '-1': 'F', '0': 'C', '1': 'G', '2': 'D', '3': 'A', '4': 'E',
  '5': 'B', '6': 'F#', '7': 'C#',
};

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

export function renderScoreView(
  container: HTMLElement,
  score: ScoreData,
  view: ScoreViewMode,
  selectedIdx: number,
  capo: number,
  onSelect: (index: number) => void,
): RenderedScoreMetrics {
  while (container.firstChild) container.removeChild(container.firstChild);
  const safeCapo = Math.max(0, Math.min(12, Math.round(Number(capo) || 0)));

  if (view === 'hidden') {
    return {
      measureWidth: 280,
      startX: 106,
      ticksPerMeasure: 16,
      totalMeasures: 1,
      outOfRangeCount: 0,
    };
  }

  const div = Math.max(1, score.divisions || 4);
  const beats = Math.max(1, score.beats_per_measure || 4);
  const beatType = Math.max(1, score.beat_type || 4);
  const measTicks = Math.max(1, Math.round((beats * 4 * div) / beatType));
  const totalMeasures = Math.max(1, Math.ceil(score.total_ticks / measTicks));
  // Group tab notes by measure with original indices preserved.
  const byMeasure = new Map<number, Array<{ idx: number; note: TabNote }>>();
  let outOfRangeCount = 0;
  score.tab_notes.forEach((note, idx) => {
    if (note.fret - safeCapo < 0) outOfRangeCount += 1;
    const m = Math.max(0, Math.floor(note.tick / measTicks));
    const list = byMeasure.get(m);
    if (list) list.push({ idx, note });
    else byMeasure.set(m, [{ idx, note }]);
  });

  // Scale uniform measure width from densest measure so multi-digit chords fit cleanly.
  let maxGroups = 4;
  for (const list of byMeasure.values()) {
    const uniqTicks = new Set(list.map((item) => item.note.tick));
    if (uniqTicks.size > maxGroups) maxGroups = uniqTicks.size;
  }
  const measureWidth = Math.max(340, Math.min(640, maxGroups * 48 + 48));
  const firstExtra = 104;
  const startX = 18;
  const totalWidth = startX + firstExtra + totalMeasures * measureWidth + 32;
  const showSheet = view === 'both' || view === 'sheet';
  const showTab = view === 'both' || view === 'tab';
  const staveY = 40;
  const tabY = showSheet ? 172 : 48;
  const height = view === 'both' ? 320 : 186;

  const renderer = new Renderer(container as HTMLDivElement, Renderer.Backends.SVG);
  renderer.resize(totalWidth, height);
  const ctx = renderer.getContext();
  ctx.setFont('IBM Plex Sans', 11);
  ctx.setFillStyle('#1a1816');
  ctx.setStrokeStyle('#1a1816');

  if (safeCapo > 0) {
    ctx.save();
    ctx.setFont('IBM Plex Mono', 11, '600');
    ctx.setFillStyle('#85560c');
    ctx.fillText(`CAPO ${safeCapo}`, startX + 2, 22);
    ctx.restore();
  }

  const isBass = (score.open_midi[0] ?? 64) < 52;
  const fifths = Math.max(-7, Math.min(7, Math.round(score.key?.fifths ?? 0)));
  const useFlats = fifths < 0;
  const keySpec = FIFTHS_TO_MAJOR_KEY[fifths] ?? 'C';

  for (let m = 0; m < totalMeasures; m++) {
    const mw = m === 0 ? measureWidth + firstExtra : measureWidth;
    const x = startX + (m === 0 ? 0 : firstExtra + m * measureWidth);
    const entries = (byMeasure.get(m) ?? [])
      .slice()
      .sort((a, b) => a.note.tick - b.note.tick);

    const stave = showSheet ? new Stave(x, staveY, mw) : null;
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
    if (stave && tabStave && m === 0) {
      new StaveConnector(stave, tabStave)
        .setType('singleLeft')
        .setContext(ctx)
        .draw();
    }
    if (stave && tabStave && m === totalMeasures - 1) {
      new StaveConnector(stave, tabStave)
        .setType('singleRight')
        .setContext(ctx)
        .draw();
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
    const groupOobFrets: boolean[][] = [];
    const groupBends: Array<Array<ReturnType<typeof summarizeBend>>> = [];

    for (const g of groups) {
      const dur = durationCode(g[0].note.duration_ticks, div);
      groupIndices.push(g.map((e) => e.idx));
      const oobFlags = g.map((e) => e.note.fret - safeCapo < 0);
      groupOobFrets.push(oobFlags);
      const bends = g.map((e) => summarizeBend(resolveNoteBends(score, e.note)));
      groupBends.push(bends);

      if (stave) {
        const keys: string[] = [];
        const accs: Array<string | undefined> = [];
        for (const e of g) {
          // Underlying concert MIDI pitch stays unchanged when capo shifts frets visually.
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
        const topBend = bends.find((b) => b !== null);
        if (topBend) {
          const sign = topBend.peakCents >= 0 ? '+' : '-';
          const ann = new Annotation(`bend ${sign}${topBend.label}`)
            .setJustification(AnnotationHorizontalJustify.CENTER)
            .setVerticalJustification(AnnotationVerticalJustify.TOP);
          ann.setFont('IBM Plex Mono', 9, '500');
          ann.setStyle({ fillStyle: '#85560c', strokeStyle: '#85560c' });
          sn.addModifier(ann, 0);
        }
        vfNotes.push(sn);
      }

      if (tabStave) {
        const tn = new VfTabNote({
          positions: g.map((e) => ({
            str: e.note.string_number,
            fret: String(e.note.fret - safeCapo),
          })),
          duration: dur,
        });
        bends.forEach((b, i) => {
          if (!b) return;
          const phrase: BendPhrase[] = [
            {
              type: b.peakCents >= 0 ? Bend.UP : Bend.DOWN,
              text: b.label,
            },
          ];
          if (b.hasRelease) {
            phrase.push({
              type: b.peakCents >= 0 ? Bend.DOWN : Bend.UP,
              text: '',
            });
          }
          const bendMod = new Bend(phrase);
          bendMod.setFont('IBM Plex Mono', 9, '500');
          bendMod.setStyle({ fillStyle: '#85560c', strokeStyle: '#85560c' });
          bendMod.setStyleLine({ strokeStyle: '#85560c', fillStyle: '#85560c' });
          tn.addModifier(bendMod, i);
        });
        vfTabs.push(tn);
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
      fmt.format(voices, Math.max(120, mw - (m === 0 ? 128 : 42)));
      const beams = stave && vfNotes.length ? Beam.generateBeams(vfNotes) : [];
      for (const v of voices) {
        if (stave && vfNotes.length && v.getTickables()[0] instanceof StaveNote) {
          v.draw(ctx, stave);
        } else if (tabStave) {
          v.draw(ctx, tabStave);
        }
      }
      for (const beam of beams) beam.setContext(ctx).draw();

      const wireHits = (
        items: Array<{ getSVGElement?: () => SVGElement | undefined }>,
        isTab: boolean,
      ) => {
        items.forEach((item, gi) => {
          const el = item.getSVGElement?.();
          if (!el) return;
          const idxs = groupIndices[gi];
          const oobs = groupOobFrets[gi];
          const bends = groupBends[gi];
          el.classList.add('vf-note-hit');
          if (idxs.includes(selectedIdx)) el.classList.add('is-sel');
          el.setAttribute('tabindex', '0');
          el.setAttribute('role', 'button');

          if (isTab && oobs.some(Boolean)) {
            const textNodes = el.querySelectorAll('text');
            textNodes.forEach((tNode) => {
              const raw = (tNode.textContent ?? '').trim();
              if (/^-\d+$/.test(raw)) {
                tNode.classList.add('vf-fret-oob');
              }
            });
          }

          const primary = score.tab_notes[idxs[0]];
          const dispFret = primary.fret - safeCapo;
          const capoLabel =
            safeCapo > 0
              ? dispFret < 0
                ? `capo fret ${dispFret} (below capo, open fret ${primary.fret})`
                : `capo fret ${dispFret} (open fret ${primary.fret})`
              : `fret ${primary.fret}`;
          const bendLabel = bends[0] ? `, bend ${bends[0].label}` : '';
          el.setAttribute(
            'aria-label',
            `String ${primary.string_number}, ${capoLabel}, tick ${primary.tick}${bendLabel}`,
          );
          el.addEventListener('click', (ev) => {
            ev.stopPropagation();
            onSelect(idxs[0]);
          });
          el.addEventListener('keydown', (ev) => {
            if (ev.key === 'Enter' || ev.key === ' ') {
              ev.preventDefault();
              ev.stopPropagation();
              onSelect(idxs[0]);
            }
          });
        });
      };
      wireHits(vfNotes, false);
      wireHits(vfTabs, true);
    }
  }

  return {
    measureWidth,
    startX: startX + firstExtra,
    ticksPerMeasure: measTicks,
    totalMeasures,
    outOfRangeCount,
  };
}

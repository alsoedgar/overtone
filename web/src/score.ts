import {
  Accidental,
  Annotation,
  AnnotationHorizontalJustify,
  AnnotationVerticalJustify,
  Beam,
  Bend,
  type BendPhrase,
  Dot,
  Formatter,
  GhostNote,
  Renderer,
  Stave,
  StaveConnector,
  StaveNote,
  TabNote as VfTabNote,
  TabStave,
  Voice,
} from 'vexflow';
import { renderScoreView as renderCompact } from './compactScore';
import {
  decomposeRestTicks,
  getInstrumentTransposition,
  pickDottedDuration,
  resolveKeySpec,
  resolveNoteBends,
  secToTick,
  spellMidiPitch,
  summarizeBend,
  type RenderedScoreMetrics,
} from './scoreTiming';
import type { ChordInfo, ScoreData, ScoreViewMode, TabNote } from './types';

function readFontStack(el: HTMLElement): { sans: string; mono: string; ink: string; accent: string } {
  const cs = typeof getComputedStyle === 'function' ? getComputedStyle(el) : null;
  const sans = cs?.getPropertyValue('--font-sans').trim() || 'system-ui, -apple-system, sans-serif';
  const mono = cs?.getPropertyValue('--font-mono').trim() || 'ui-monospace, Consolas, monospace';
  const ink = cs?.getPropertyValue('--paper-ink').trim() || '#1a1816';
  const accent = '#85560c';
  return { sans, mono, ink, accent };
}

function getChordTick(score: ScoreData, ch: ChordInfo): number {
  if (typeof ch.tick === 'number' && Number.isFinite(ch.tick)) {
    return Math.max(0, Math.round(ch.tick));
  }
  if (typeof ch.start_sec === 'number' && Number.isFinite(ch.start_sec)) {
    return secToTick(score, ch.start_sec);
  }
  return 0;
}

export function renderScoreView(...args: Parameters<typeof renderCompact>): RenderedScoreMetrics {
  try {
    return engrave(...args);
  } catch (error) {
    // A single malformed beat must not leave the remaining song blank.
    console.warn('Using proportional notation for this score.', error);
    return renderCompact(...args);
  }
}

function engrave(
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

  let maxNoteEndTick = Math.max(0, score.total_ticks || 0);
  const byMeasure = new Map<number, Array<{ idx: number; note: TabNote }>>();
  let outOfRangeCount = 0;

  score.tab_notes.forEach((note, idx) => {
    if (note.fret - safeCapo < 0) outOfRangeCount += 1;
    const endTick = Math.max(0, note.tick) + Math.max(1, note.duration_ticks);
    if (endTick > maxNoteEndTick) maxNoteEndTick = endTick;
    const m = Math.max(0, Math.floor(note.tick / measTicks));
    const list = byMeasure.get(m);
    if (list) list.push({ idx, note });
    else byMeasure.set(m, [{ idx, note }]);
  });

  const chordsByMeasure = new Map<number, Array<{ tick: number; symbol: string }>>();
  if (Array.isArray(score.chords)) {
    for (const ch of score.chords) {
      if (!ch.symbol) continue;
      const tick = getChordTick(score, ch);
      if (tick > maxNoteEndTick) maxNoteEndTick = tick;
      const m = Math.max(0, Math.floor(tick / measTicks));
      const list = chordsByMeasure.get(m);
      if (list) list.push({ tick, symbol: ch.symbol });
      else chordsByMeasure.set(m, [{ tick, symbol: ch.symbol }]);
    }
  }

  const totalMeasures = Math.max(1, Math.ceil(maxNoteEndTick / measTicks));

  // Per-measure density-based widths so empty measures stay compact and dense chords breathe.
  const measureWidths: number[] = [];
  const measureStarts: number[] = [];
  const firstExtra = 114;
  const startX = 18;
  let cursorX = startX;

  for (let m = 0; m < totalMeasures; m++) {
    const entries = byMeasure.get(m) ?? [];
    const uniqTicks = new Set(entries.map((item) => item.note.tick));
    const chordCount = chordsByMeasure.get(m)?.length ?? 0;
    const groupCount = Math.max(uniqTicks.size, Math.min(4, chordCount));
    const contentW =
      uniqTicks.size === 0
        ? 180
        : Math.max(240, Math.min(620, groupCount * 54 + 62));
    const mw = m === 0 ? contentW + firstExtra : contentW;
    measureStarts.push(cursorX);
    measureWidths.push(mw);
    cursorX += mw;
  }

  const avgMeasureWidth =
    measureWidths.reduce((sum, w) => sum + w, 0) / Math.max(1, measureWidths.length);
  const totalWidth = cursorX + 34;

  const showSheet = view === 'both' || view === 'sheet';
  const showTab = view === 'both' || view === 'tab';
  const staveY = 66;
  const tabY = showSheet ? 196 : 66;
  const height = view === 'both' ? 350 : 210;

  const fonts = readFontStack(container);
  // Keep individual SVGs small. Multi-minute recordings easily span tens
  // of thousands of pixels and can exceed browser surface limits.
  const strip = document.createElement('div');
  strip.className = 'score-strip';
  container.append(strip);
  const chunkSize = 4;
  function makeChunk(left: number, measure: number) {
    const section = document.createElement('div');
    strip.append(section);
    const right = measureStarts[measure + chunkSize] ?? totalWidth;
    const renderer = new Renderer(section, Renderer.Backends.SVG);
    renderer.resize(right - left, height);
    const context = renderer.getContext();
    context.setFont(fonts.sans, 11);
    context.setFillStyle(fonts.ink);
    context.setStrokeStyle(fonts.ink);
    return context;
  }
  let chunkLeft = 0;
  let ctx = makeChunk(0, 0);

  if (safeCapo > 0) {
    ctx.save();
    ctx.setFont(fonts.mono, 11, '600');
    ctx.setFillStyle(fonts.accent);
    ctx.fillText(`CAPO ${safeCapo}`, startX + 2, 22);
    ctx.restore();
  }

  const trans = getInstrumentTransposition(score);
  const { keySpec, useFlats } = resolveKeySpec(score.key);
  const usedBendIndices = new Set<number>();
  const tickAnchors: Array<{ tick: number; x: number }> = [];

  let beamGroups: ReturnType<typeof Beam.getDefaultBeamGroups> | undefined;
  try {
    beamGroups = Beam.getDefaultBeamGroups(`${beats}/${beatType}`);
  } catch {
    beamGroups = undefined;
  }

  const clefName = trans.clef;

  for (let m = 0; m < totalMeasures; m++) {
    const mw = measureWidths[m];
    if (m > 0 && m % chunkSize === 0) {
      chunkLeft = measureStarts[m];
      ctx = makeChunk(chunkLeft, m);
    }
    const x = measureStarts[m] - chunkLeft;
    const measureStartTick = m * measTicks;
    const entries = (byMeasure.get(m) ?? [])
      .slice()
      .sort((a, b) => a.note.tick - b.note.tick || a.note.midi_pitch - b.note.midi_pitch);

    const stave = showSheet ? new Stave(x, staveY, mw) : null;
    const tabStave = showTab
      ? new TabStave(x, tabY, mw, { numLines: Math.max(4, score.open_midi.length) })
      : null;

    if (stave) {
      if (m === 0) {
        stave.addClef(clefName);
        stave.addKeySignature(keySpec);
        stave.addTimeSignature(`${beats}/${beatType}`);
      }
      stave.setMeasure(m + 1);
      stave.setContext(ctx).draw();
      if (m === 0 && trans.subClef8vb) {
        ctx.save();
        ctx.setFont(fonts.mono, 9, '700');
        ctx.setFillStyle(fonts.ink);
        ctx.fillText('8', x + 22, clefName === 'bass' ? staveY + 56 : staveY + 58);
        ctx.restore();
      }
    }
    if (tabStave) {
      if (m === 0) tabStave.addClef('tab');
      tabStave.setContext(ctx).draw();
    }
    if (stave && tabStave && m === 0) {
      const commonStart = Math.max(stave.getNoteStartX(), tabStave.getNoteStartX());
      stave.setNoteStartX(commonStart);
      tabStave.setNoteStartX(commonStart);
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

    // Draw chord symbols above the staff/tab for this measure.
    const measureChords = (chordsByMeasure.get(m) ?? []).slice().sort((a, b) => a.tick - b.tick);
    if (measureChords.length > 0) {
      const innerStart = (stave ?? tabStave)!.getNoteStartX();
      const innerEnd = x + mw - 14;
      const innerSpan = Math.max(40, innerEnd - innerStart);
      const chordY = showSheet ? staveY - 22 : tabY - 18;
      let lastChordRight = -Infinity;
      ctx.save();
      ctx.setFont(fonts.sans, 12, '700');
      ctx.setFillStyle(fonts.accent);
      for (const ch of measureChords) {
        const frac = Math.max(0, Math.min(1, (ch.tick - measureStartTick) / measTicks));
        const cx = Math.max(lastChordRight + 10, innerStart + frac * innerSpan);
        if (cx > innerEnd + 8) continue;
        ctx.fillText(ch.symbol, cx, chordY);
        lastChordRight = cx + ch.symbol.length * 7.5;
      }
      ctx.restore();
    }

    if (!entries.length) continue;

    // Group simultaneous notes by tick and sort each chord ascending by MIDI pitch.
    const groups: Array<Array<{ idx: number; note: TabNote }>> = [];
    for (const item of entries) {
      const prev = groups[groups.length - 1];
      if (prev && prev[0].note.tick === item.note.tick) prev.push(item);
      else groups.push([item]);
    }
    for (const g of groups) {
      g.sort((a, b) => a.note.midi_pitch - b.note.midi_pitch);
    }

    const vfNotes: StaveNote[] = [];
    const vfTabs: Array<VfTabNote | GhostNote> = [];
    const noteToGroupIdx: Array<{ isRest: boolean; groupIdx: number }> = [];
    const groupIndices: number[][] = [];
    const groupOobFrets: boolean[][] = [];
    const groupBends: Array<Array<ReturnType<typeof summarizeBend>>> = [];
    const groupTicks: number[] = [];

    const pushRest = (restDur: ReturnType<typeof pickDottedDuration>) => {
      if (stave) {
        const rn = new StaveNote({
          clef: clefName,
          keys: [clefName === 'bass' ? 'd/3' : 'b/4'],
          duration: `${restDur.base}r`,
          dots: restDur.dots,
        });
        if (restDur.dots > 0) Dot.buildAndAttach([rn], { all: true });
        vfNotes.push(rn);
      }
      if (tabStave) {
        // An empty TabNote still needs a string position during formatting.
        vfTabs.push(new GhostNote({ duration: restDur.base, dots: restDur.dots }));
      }
      noteToGroupIdx.push({ isRest: true, groupIdx: -1 });
    };

    let expectedTick = measureStartTick;
    const minGapTicks = Math.max(1, Math.round(div * 0.25));

    for (let gi = 0; gi < groups.length; gi++) {
      const g = groups[gi];
      const tick = g[0].note.tick;
      const gap = tick - expectedTick;
      if (gap >= minGapTicks) {
        const rests = decomposeRestTicks(gap, div);
        for (const r of rests) pushRest(r);
      }

      const dur = pickDottedDuration(g[0].note.duration_ticks, div);
      groupIndices.push(g.map((e) => e.idx));
      groupOobFrets.push(g.map((e) => e.note.fret - safeCapo < 0));
      groupTicks.push(tick);
      const bends = g.map((e) => summarizeBend(resolveNoteBends(score, e.note, usedBendIndices)));
      groupBends.push(bends);

      if (stave) {
        const keys: string[] = [];
        for (const e of g) {
          const writtenMidi = e.note.midi_pitch + trans.octaveShift;
          keys.push(spellMidiPitch(writtenMidi, useFlats).vfKey);
        }
        const sn = new StaveNote({
          clef: clefName,
          keys,
          duration: dur.base,
          dots: dur.dots,
        });
        if (dur.dots > 0) {
          Dot.buildAndAttach([sn], { all: true });
        }
        const topBend = bends.find((b) => b !== null);
        if (topBend) {
          const sign = topBend.peakCents >= 0 ? '+' : '-';
          const ann = new Annotation(`bend ${sign}${topBend.label}`)
            .setJustification(AnnotationHorizontalJustify.CENTER)
            .setVerticalJustification(AnnotationVerticalJustify.TOP);
          ann.setFont(fonts.mono, 9, '500');
          ann.setStyle({ fillStyle: fonts.accent, strokeStyle: fonts.accent });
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
          duration: dur.base,
          dots: dur.dots,
        });
        if (dur.dots > 0) {
          Dot.buildAndAttach([tn], { all: true });
        }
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
          bendMod.setFont(fonts.mono, 9, '500');
          bendMod.setStyle({ fillStyle: fonts.accent, strokeStyle: fonts.accent });
          bendMod.setStyleLine({ strokeStyle: fonts.accent, fillStyle: fonts.accent });
          tn.addModifier(bendMod, i);
        });
        vfTabs.push(tn);
      }

      noteToGroupIdx.push({ isRest: false, groupIdx: gi });
      expectedTick = Math.max(expectedTick, tick + dur.ticks);
    }

    const voices: Voice[] = [];
    const staveVoices: Voice[] = [];
    const fmt = new Formatter();
    if (stave && vfNotes.length) {
      const v = new Voice({ numBeats: beats, beatValue: beatType }).setStrict(false);
      v.addTickables(vfNotes);
      voices.push(v);
      staveVoices.push(v);
      fmt.joinVoices([v]);
    }
    if (tabStave && vfTabs.length) {
      const tv = new Voice({ numBeats: beats, beatValue: beatType }).setStrict(false);
      tv.addTickables(vfTabs);
      voices.push(tv);
      fmt.joinVoices([tv]);
    }

    if (staveVoices.length) {
      Accidental.applyAccidentals(staveVoices, keySpec);
    }

    if (voices.length) {
      const availW = Math.max(110, mw - (m === 0 ? firstExtra + 28 : 42));
      fmt.format(voices, availW);
      const beams =
        stave && vfNotes.length
          ? Beam.generateBeams(vfNotes, beamGroups ? { groups: beamGroups } : undefined)
          : [];

      for (const v of voices) {
        if (stave && vfNotes.length && v.getTickables()[0] instanceof StaveNote) {
          v.draw(ctx, stave);
        } else if (tabStave) {
          v.draw(ctx, tabStave);
        }
      }
      for (const beam of beams) beam.setContext(ctx).draw();

      // Collect tick anchors from formatted note x-coordinates for accurate playhead tracking.
      const anchorItems = stave && vfNotes.length ? vfNotes : vfTabs;
      anchorItems.forEach((item, ii) => {
        const meta = noteToGroupIdx[ii];
        if (!meta || meta.isRest) return;
        const absX = item.getAbsoluteX();
        if (Number.isFinite(absX)) {
          tickAnchors.push({ tick: groupTicks[meta.groupIdx], x: chunkLeft + absX });
        }
      });

      const wireHits = (
        items: Array<{ getSVGElement?: () => SVGElement | undefined }>,
        isTab: boolean,
      ) => {
        items.forEach((item, ii) => {
          const meta = noteToGroupIdx[ii];
          if (!meta || meta.isRest) return;
          const gi = meta.groupIdx;
          const el = item.getSVGElement?.();
          if (!el) return;
          const idxs = groupIndices[gi];
          const oobs = groupOobFrets[gi];
          const bends = groupBends[gi];
          el.classList.add('vf-note-hit');
          el.setAttribute('data-notes', idxs.join(' '));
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

          // Allow clicking individual chord noteheads (sheet) or fret numerals (tab).
          if (!isTab && idxs.length > 1) {
            const heads = el.querySelectorAll('.vf-notehead');
            heads.forEach((head, hi) => {
              const noteIdx = idxs[hi] ?? idxs[0];
              head.addEventListener('click', (ev) => {
                ev.stopPropagation();
                onSelect(noteIdx);
              });
            });
          } else if (isTab && idxs.length > 1) {
            const texts = el.querySelectorAll('text');
            texts.forEach((tNode, ti) => {
              const noteIdx = idxs[ti] ?? idxs[0];
              tNode.addEventListener('click', (ev) => {
                ev.stopPropagation();
                onSelect(noteIdx);
              });
            });
          }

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
    measureWidth: Math.round(avgMeasureWidth),
    startX: startX + firstExtra,
    ticksPerMeasure: measTicks,
    totalMeasures,
    outOfRangeCount,
    measureWidths,
    measureStarts,
    tickAnchors,
    keySpec,
    capo: safeCapo,
  };
}

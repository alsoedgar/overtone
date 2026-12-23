import {
  getInstrumentTransposition,
  resolveKeySpec,
  secToTick,
  spellMidiPitch,
  type RenderedScoreMetrics,
} from './scoreTiming';
import type { ScoreData, ScoreViewMode } from './types';

// The compact build uses proportional timing so the score, tab and cursor
// share the same x-coordinate even when no engraving library is installed.
export function renderScoreView(
  container: HTMLElement,
  score: ScoreData,
  view: ScoreViewMode,
  selectedIdx: number,
  capo: number,
  onSelect: (index: number) => void,
): RenderedScoreMetrics {
  const safeCapo = Math.max(0, Math.min(12, Math.round(Number(capo) || 0)));
  const div = Math.max(1, score.divisions || 4);
  const beats = Math.max(1, score.beats_per_measure || 4);
  const beatType = Math.max(1, score.beat_type || 4);
  const ticksPerMeasure = Math.max(1, Math.round((beats * 4 * div) / beatType));

  let maxTick = Math.max(0, score.total_ticks || 0);
  for (const n of score.tab_notes) {
    const end = Math.max(0, n.tick) + Math.max(1, n.duration_ticks);
    if (end > maxTick) maxTick = end;
  }
  const totalMeasures = Math.max(1, Math.ceil(maxTick / ticksPerMeasure));
  const measureWidth = Math.max(320, Math.min(640, ticksPerMeasure * 23));
  const measurePadLeft = 18;
  const measurePadRight = 14;
  const startX = 104;
  const width = startX + totalMeasures * measureWidth;
  const tabY = view === 'both' ? 196 : 62;
  const height = view === 'sheet' ? 186 : tabY + 20 * score.open_midi.length + 14;
  const ns = 'http://www.w3.org/2000/svg';
  const cs = typeof getComputedStyle === 'function' ? getComputedStyle(container) : null;
  const monoFont = cs?.getPropertyValue('--font-mono').trim() || 'ui-monospace, Consolas, monospace';
  const ink = cs?.getPropertyValue('--paper-ink').trim() || '#1a1816';
  const paper = cs?.getPropertyValue('--paper').trim() || '#f4eee1';
  const accent = '#85560c';

  const strip = document.createElement('div');
  strip.className = 'score-strip';
  container.replaceChildren(strip);
  const chunkSize = 4;
  const chunks = Array.from({ length: Math.ceil(totalMeasures / chunkSize) }, (_, i) => {
    const svg = document.createElementNS(ns, 'svg');
    const left = i ? startX + i * chunkSize * measureWidth : 0;
    const right = (i + 1) * chunkSize >= totalMeasures
      ? width + 24 : startX + (i + 1) * chunkSize * measureWidth;
    const section = document.createElement('div');
    const span = right - left;
    svg.setAttribute('width', String(span));
    svg.setAttribute('height', String(height));
    svg.setAttribute('viewBox', `${left} 0 ${span} ${height}`);
    svg.setAttribute('font-family', monoFont);
    svg.setAttribute('font-size', '13');
    svg.setAttribute('text-anchor', 'middle');
    section.append(svg);
    strip.append(section);
    return svg;
  });

  function chunk(tick: number) {
    const i = Math.floor(tick / ticksPerMeasure / chunkSize);
    return chunks[Math.max(0, Math.min(chunks.length - 1, i))];
  }

  function draw(tag: string, attrs: Record<string, string | number>, parent: SVGElement = chunks[0]) {
    const shape = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) shape.setAttribute(key, String(value));
    parent.append(shape);
    return shape;
  }

  function noteXForTick(tick: number): number {
    const m = Math.max(0, Math.floor(tick / ticksPerMeasure));
    const localTick = tick - m * ticksPerMeasure;
    const innerW = Math.max(40, measureWidth - measurePadLeft - measurePadRight);
    return startX + m * measureWidth + measurePadLeft + (localTick / ticksPerMeasure) * innerW;
  }

  function staff(top: number, lines: number, spacing: number): void {
    for (let i = 0; i < lines; i++) {
      const y = top + i * spacing;
      for (const svg of chunks) {
        draw('path', { d: `M58 ${y}H${width}`, stroke: '#8c857a' }, svg);
      }
    }
    for (let m = 0; m <= totalMeasures; m++) {
      const x = m ? startX + m * measureWidth : 58;
      const svg = chunk(m * ticksPerMeasure);
      draw('path', { d: `M${x} ${top}v${(lines - 1) * spacing}`, stroke: '#4e4941' }, svg);
      if (m < totalMeasures) {
        draw('text', { x: x + 12, y: top - 16, 'font-size': 10, fill: '#6b6152' }, svg).textContent =
          String(m + 1);
      }
    }
  }

  const trans = getInstrumentTransposition(score);
  const { keySpec, useFlats } = resolveKeySpec(score.key);
  const bass = trans.isBass;

  if (safeCapo > 0) {
    draw('text', {
      x: 62,
      y: 22,
      'text-anchor': 'start',
      'font-size': 11,
      'font-weight': 700,
      fill: accent,
    }).textContent = `CAPO ${safeCapo}`;
  }

  if (view !== 'tab') {
    staff(72, 5, 12);
    draw('text', { x: 30, y: 95, 'font-size': 11, 'font-weight': 700, fill: ink }).textContent =
      bass ? (trans.subClef8vb ? 'Bass 8vb' : 'Bass') : (trans.subClef8vb ? 'Treble 8vb' : 'Treble');
    draw('text', { x: 30, y: 112, 'font-size': 10, fill: '#5b5244' }).textContent =
      `${keySpec} · ${beats}/${beatType}`;
  }
  if (view !== 'sheet') {
    staff(tabY, score.open_midi.length, 20);
    score.open_midi.forEach((midi, i) => {
      const sp = spellMidiPitch(midi + safeCapo, useFlats);
      draw('text', { x: 30, y: tabY + i * 20 + 4, 'font-size': 11, fill: ink }).textContent =
        sp.display;
    });
  }

  // Chord symbols above the top staff.
  if (Array.isArray(score.chords) && score.chords.length > 0) {
    const chordY = view === 'tab' ? tabY - 26 : 42;
    for (const ch of score.chords) {
      if (!ch.symbol) continue;
      const tick =
        typeof ch.tick === 'number'
          ? Math.max(0, ch.tick)
          : typeof ch.start_sec === 'number'
            ? secToTick(score, ch.start_sec)
            : 0;
      const cx = noteXForTick(tick);
      draw('text', {
        x: cx,
        y: chordY,
        'font-size': 11,
        'font-weight': 700,
        fill: accent,
      }, chunk(tick)).textContent = ch.symbol;
    }
  }

  let outOfRangeCount = 0;
  const tickAnchors: Array<{ tick: number; x: number }> = [];
  score.tab_notes.forEach((note, i) => {
    const x = noteXForTick(note.tick);
    tickAnchors.push({ tick: note.tick, x });
    const fret = note.fret - safeCapo;
    if (fret < 0) outOfRangeCount++;
    const sp = spellMidiPitch(note.midi_pitch, useFlats);
    const writtenSp = spellMidiPitch(note.midi_pitch + trans.octaveShift, useFlats);
    const group = draw('g', {
      class: i === selectedIdx ? 'vf-note-hit is-sel' : 'vf-note-hit',
      'data-notes': i,
      role: 'button',
      tabindex: 0,
      'aria-label': `${sp.display}, string ${note.string_number}, fret ${fret}`,
    }, chunk(note.tick));
    group.addEventListener('click', () => onSelect(i));
    group.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        event.stopPropagation();
        onSelect(i);
      }
    });
    if (view !== 'sheet') {
      const y = tabY + 20 * (note.string_number - 1);
      draw('rect', { x: x - 9, y: y - 9, width: 18, height: 18, fill: paper }, group);
      draw('text', { x, y: y + 4, fill: fret < 0 ? '#9e2a2b' : ink }, group).textContent =
        String(fret);
    }
    if (view !== 'tab') {
      // E4 (degree 37) and G2 (degree 25) are the bottom lines of treble and bass staves.
      const writtenMidi = note.midi_pitch + trans.octaveShift;
      const letterIdx = 'CDEFGAB'.indexOf(writtenSp.letter.toUpperCase());
      const degree = Math.floor(writtenMidi / 12) * 7 + Math.max(0, letterIdx);
      const y = 120 - 6 * (degree - (bass ? 25 : 37));
      for (let ledger = 132; ledger <= y; ledger += 12) {
        draw('path', { d: `M${x - 10} ${ledger}h20`, stroke: ink }, group);
      }
      for (let ledger = 60; ledger >= y; ledger -= 12) {
        draw('path', { d: `M${x - 10} ${ledger}h20`, stroke: ink }, group);
      }
      if (writtenSp.acc) {
        draw('text', { x: x - 13, y: y + 4, fill: ink }, group).textContent =
          writtenSp.acc === 'b' ? '♭' : '♯';
      }
      const noteBeats = note.duration_ticks / div;
      draw(
        'ellipse',
        {
          cx: x,
          cy: y,
          rx: 6,
          ry: 4.5,
          stroke: ink,
          fill: noteBeats >= 2 ? paper : ink,
        },
        group,
      );
      if (noteBeats < 4) {
        const dir = y < 96 ? 1 : -1;
        const stem = x - dir * 5.5;
        draw('path', { d: `M${stem} ${y}v${dir * 27}`, stroke: ink }, group);
        for (let j = 0; j < (noteBeats < 0.5 ? 2 : noteBeats < 1 ? 1 : 0); j++) {
          draw(
            'path',
            {
              d: `M${stem} ${y + dir * (27 - j * 6)}l8 ${-dir * 7}`,
              stroke: ink,
              'stroke-width': 2,
            },
            group,
          );
        }
      }
    }
  });

  return {
    measureWidth,
    startX,
    ticksPerMeasure,
    totalMeasures,
    outOfRangeCount,
    tickAnchors: tickAnchors.sort((a, b) => a.tick - b.tick),
    keySpec,
    capo: safeCapo,
  };
}

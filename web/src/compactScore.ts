import { midiName } from './api';
import type { RenderedScoreMetrics } from './scoreTiming';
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
  const ticksPerMeasure = Math.max(1, Math.round(
    score.beats_per_measure * 4 * score.divisions / score.beat_type,
  ));
  const totalMeasures = Math.max(1, Math.ceil(score.total_ticks / ticksPerMeasure));
  const measureWidth = Math.max(320, Math.min(640, ticksPerMeasure * 23));
  const startX = 82;
  const width = startX + totalMeasures * measureWidth;
  const tabY = view === 'both' ? 185 : 52;
  const height = view === 'sheet' ? 174 : tabY + 20 * score.open_midi.length + 12;
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('width', String(width + 24));
  svg.setAttribute('height', String(height));
  svg.setAttribute('font-family', 'Consolas, monospace');
  svg.setAttribute('font-size', '13');
  svg.setAttribute('text-anchor', 'middle');
  container.replaceChildren(svg);

  function draw(tag: string, attrs: Record<string, string | number>, parent: SVGElement = svg) {
    const shape = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) shape.setAttribute(key, String(value));
    parent.append(shape);
    return shape;
  }

  function staff(top: number, lines: number, spacing: number): void {
    for (let i = 0; i < lines; i++) {
      const y = top + i * spacing;
      draw('path', { d: 'M58 ' + y + 'H' + width, stroke: '#8c857a' });
    }
    for (let m = 0; m <= totalMeasures; m++) {
      const x = m ? startX + m * measureWidth : 58;
      draw('path', { d: 'M' + x + ' ' + top + 'v' + (lines - 1) * spacing, stroke: '#4e4941' });
      if (m < totalMeasures) draw('text', { x: x + 12, y: top - 18 }).textContent = String(m + 1);
    }
  }

  const bass = (score.open_midi[0] ?? 64) < 52;
  if (view !== 'tab') {
    staff(62, 5, 12);
    draw('text', { x: 30, y: 91 }).textContent = bass ? 'Bass' : 'Treble';
  }
  if (view !== 'sheet') {
    staff(tabY, score.open_midi.length, 20);
    score.open_midi.forEach((midi, i) => {
      draw('text', { x: 30, y: tabY + i * 20 + 4 }).textContent = midiName(midi + capo);
    });
  }

  let outOfRangeCount = 0;
  score.tab_notes.forEach((note, i) => {
    const x = startX + measureWidth * note.tick / ticksPerMeasure;
    const fret = note.fret - capo;
    if (fret < 0) outOfRangeCount++;
    const name = midiName(note.midi_pitch);
    const group = draw('g', {
      class: i === selectedIdx ? 'vf-note-hit is-sel' : 'vf-note-hit',
      role: 'button', tabindex: 0,
      'aria-label': name + ', string ' + note.string_number + ', fret ' + fret,
    });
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
      draw('rect', { x: x - 9, y: y - 9, width: 18, height: 18, fill: '#f4eee1' }, group);
      draw('text', { x, y: y + 4, fill: fret < 0 ? '#9e2a2b' : '#191714' }, group).textContent = String(fret);
    }
    if (view !== 'tab') {
      // E4 and G2 are the bottom lines of treble and bass staves.
      const degree = Math.floor(note.midi_pitch / 12) * 7 + 'CDEFGAB'.indexOf(name[0]);
      const y = 110 - 6 * (degree - (bass ? 25 : 37));
      for (let ledger = 122; ledger <= y; ledger += 12) {
        draw('path', { d: 'M' + (x - 10) + ' ' + ledger + 'h20', stroke: '#191714' }, group);
      }
      for (let ledger = 50; ledger >= y; ledger -= 12) {
        draw('path', { d: 'M' + (x - 10) + ' ' + ledger + 'h20', stroke: '#191714' }, group);
      }
      if (name.includes('#')) draw('text', { x: x - 13, y: y + 4 }, group).textContent = '♯';
      const beats = note.duration_ticks / Math.max(1, score.divisions);
      draw('ellipse', { cx: x, cy: y, rx: 6, ry: 4.5, stroke: '#191714',
        fill: beats >= 2 ? '#f4eee1' : '#191714' }, group);
      if (beats < 4) {
        const dir = y < 86 ? 1 : -1;
        const stem = x - dir * 5.5;
        draw('path', { d: 'M' + stem + ' ' + y + 'v' + dir * 27, stroke: '#191714' }, group);
        for (let j = 0; j < (beats < 0.5 ? 2 : beats < 1 ? 1 : 0); j++) {
          draw('path', { d: 'M' + stem + ' ' + (y + dir * (27 - j * 6)) + 'l8 ' + -dir * 7,
            stroke: '#191714', 'stroke-width': 2 }, group);
        }
      }
    }
  });
  return { measureWidth, startX, ticksPerMeasure, totalMeasures, outOfRangeCount };
}

import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const server = await createServer({
  root: fileURLToPath(new URL('.', import.meta.url)),
  configFile: false,
  optimizeDeps: { noDiscovery: true, include: [] },
  server: { middlewareMode: true, hmr: false, ws: false },
  appType: 'custom',
});
const [
  { spotifyEmbedUrl },
  { captionAt, parseLrc, formatLrc },
  scoreTiming,
  synth,
  pianoRoll,
] = await Promise.all([
  server.ssrLoadModule('/src/api.ts'),
  server.ssrLoadModule('/src/captions.ts'),
  server.ssrLoadModule('/src/scoreTiming.ts'),
  server.ssrLoadModule('/src/synth.ts'),
  server.ssrLoadModule('/src/pianoRoll.ts'),
]).finally(() => server.close());

const cues = [
  { time_sec: 1, end_sec: 2, text: 'First' },
  { time_sec: 4, end_sec: 5, text: 'Second' },
];

test('captions clear during the intro, instrumental breaks and outro', () => {
  assert.deepEqual(captionAt([], 0), { current: -1, next: 0 });
  assert.deepEqual(captionAt(cues, 0), { current: -1, next: 0 });
  assert.deepEqual(captionAt(cues, 2), { current: -1, next: 1 });
  assert.deepEqual(captionAt(cues, 6), { current: -1, next: 2 });
});

test('seeking backwards and looping restore the correct cue', () => {
  assert.deepEqual(captionAt(cues, 4), { current: 1, next: 2 });
  assert.deepEqual(captionAt(cues, 1), { current: 0, next: 1 });
  assert.equal(captionAt(cues, 1.99).current, 0);
});

test('LRC lines stay up until the next timestamp', () => {
  const lines = parseLrc('[00:03.00][00:10.00]Repeat\n[00:06.50]Bridge');
  assert.deepEqual(parseLrc(formatLrc(lines)), lines);
  assert.equal(captionAt(lines, 6.49).current, 0);
  assert.equal(captionAt(lines, 6.5).current, 1);
  assert.equal(captionAt(lines, 11).current, 2);
});

test('Spotify resources use the official embed URL', () => {
  for (const type of ['track', 'album', 'playlist', 'episode']) {
    const path = type + '/4uLU6hMCjMI75M1A2tKUQC';
    assert.equal(spotifyEmbedUrl('https://open.spotify.com/' + path),
      'https://open.spotify.com/embed/' + path);
  }
});

test('the player rejects arbitrary URLs and noncanonical paths', () => {
  const track = 'https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC';
  for (const url of [
    undefined, '', track.replace('https:', 'http:'),
    track.replace('.com', '.com.example.org'), track.replace('track', 'artist'),
    track + '/extra', track + '?redirect=example.org', track + '#fragment',
  ]) {
    assert.equal(spotifyEmbedUrl(url), null);
  }
});

test('filterScoreNotes never silently falls back to other instruments', () => {
  const notes = [
    { midi_pitch: 64, start_sec: 0, end_sec: 0.5, instrument: 'guitar' },
    { midi_pitch: 69, start_sec: 0.5, end_sec: 1.0, instrument: 'vocals' },
    { midi_pitch: 40, start_sec: 0, end_sec: 1.0, instrument: 'bass' },
  ];
  assert.equal(synth.filterScoreNotes(notes, 'piano').length, 0);
  assert.equal(synth.filterScoreNotes(notes, 'ukulele').length, 0);
  assert.equal(synth.filterScoreNotes(notes, 'guitar').length, 1);
  assert.equal(synth.filterScoreNotes(notes, 'dropd').length, 1);
  assert.equal(synth.filterScoreNotes(notes, 'vocals').length, 1);
  assert.equal(synth.filterScoreNotes(notes, 'all').length, 3);
});

test('resolveNoteBends prefers embedded bends and matches closest unused score note', () => {
  const embedded = [{ time_sec: 0.1, cents: 150 }];
  const score = {
    title: 't',
    tempo_bpm: 120,
    divisions: 4,
    beats_per_measure: 4,
    beat_type: 4,
    total_ticks: 16,
    duration_sec: 2,
    tuning_name: 'Standard Guitar',
    open_midi: [64, 59, 55, 50, 45, 40],
    max_fret: 20,
    beats_sec: [],
    key: null,
    chords: [],
    notes: [
      { midi_pitch: 64, start_sec: 0.09, end_sec: 0.5, pitch_bends: [{ time_sec: 0.1, cents: 200 }] },
      { midi_pitch: 64, start_sec: 0.01, end_sec: 0.5, pitch_bends: [{ time_sec: 0.05, cents: 100 }] },
    ],
    tab_notes: [],
  };
  // Embedded tab bends win.
  assert.deepEqual(
    scoreTiming.resolveNoteBends(score, { string_number: 1, fret: 0, midi_pitch: 64, tick: 0, duration_ticks: 4, velocity: 0.8, pitch_bends: embedded }),
    embedded,
  );
  // Closest match (0.01s away beats 0.09s away) is picked first and tracked in used set.
  const used = new Set();
  const first = scoreTiming.resolveNoteBends(
    score,
    { string_number: 1, fret: 0, midi_pitch: 64, tick: 0, duration_ticks: 4, velocity: 0.8 },
    used,
  );
  assert.equal(first[0].cents, 100);
  assert.ok(used.has(1));
  const second = scoreTiming.resolveNoteBends(
    score,
    { string_number: 1, fret: 0, midi_pitch: 64, tick: 0, duration_ticks: 4, velocity: 0.8 },
    used,
  );
  assert.equal(second[0].cents, 200);
  assert.ok(used.has(0));
  const third = scoreTiming.resolveNoteBends(
    score,
    { string_number: 1, fret: 0, midi_pitch: 64, tick: 0, duration_ticks: 4, velocity: 0.8 },
    used,
  );
  assert.deepEqual(third, []);
});

test('summarizeBend thresholds and releases', () => {
  assert.equal(scoreTiming.summarizeBend([{ cents: 20 }]), null);
  assert.deepEqual(scoreTiming.summarizeBend([{ cents: 40 }]), { peakCents: 40, label: '1/4', hasRelease: false });
  assert.deepEqual(scoreTiming.summarizeBend([{ cents: 100 }]), { peakCents: 100, label: '1/2', hasRelease: false });
  assert.deepEqual(scoreTiming.summarizeBend([{ cents: 200 }, { cents: 0 }]), { peakCents: 200, label: 'full', hasRelease: true });
});

test('key signatures, enharmonic spelling, transposition, and dotted durations', () => {
  assert.deepEqual(scoreTiming.resolveKeySpec({ fifths: -2, is_minor: true }), {
    keySpec: 'Gm',
    useFlats: true,
    fifths: -2,
    isMinor: true,
  });
  assert.deepEqual(scoreTiming.resolveKeySpec({ fifths: 3, is_minor: false }), {
    keySpec: 'A',
    useFlats: false,
    fifths: 3,
    isMinor: false,
  });
  assert.equal(scoreTiming.spellMidiPitch(58, true).vfKey, 'bb/3');
  assert.equal(scoreTiming.spellMidiPitch(58, false).vfKey, 'a#/3');
  assert.equal(scoreTiming.spellMidiPitch(58, true).display, 'B♭3');

  const gtr = scoreTiming.getInstrumentTransposition({ tuning_name: 'Standard Guitar', open_midi: [64, 59, 55, 50, 45, 40] });
  assert.equal(gtr.octaveShift, 12);
  assert.equal(gtr.clef, 'treble');
  assert.equal(gtr.subClef8vb, true);

  const bass = scoreTiming.getInstrumentTransposition({ tuning_name: 'Bass 4-string', open_midi: [43, 38, 33, 28] });
  assert.equal(bass.octaveShift, 12);
  assert.equal(bass.clef, 'bass');
  assert.equal(bass.subClef8vb, true);

  const uke = scoreTiming.getInstrumentTransposition({ tuning_name: 'Ukulele', open_midi: [69, 64, 60, 67] });
  assert.equal(uke.octaveShift, 0);
  assert.equal(uke.subClef8vb, false);

  assert.equal(scoreTiming.pickDottedDuration(6, 4).code, 'qd');
  assert.equal(scoreTiming.pickDottedDuration(3, 4).code, '8d');
  assert.equal(scoreTiming.pickDottedDuration(12, 4).code, 'hd');
  assert.deepEqual(scoreTiming.decomposeRestTicks(6, 4).map((r) => r.code), ['qd']);
});

test('assignFretPositions spreads overlapping E4-D6 notes across multiple strings', () => {
  const dropDTuning = [64, 59, 55, 50, 45, 38];
  const notes = [
    { midi: 64, startSec: 0.0, endSec: 1.0 }, // E4
    { midi: 66, startSec: 0.1, endSec: 1.1 }, // F#4
    { midi: 67, startSec: 0.2, endSec: 1.2 }, // G4
    { midi: 69, startSec: 0.3, endSec: 1.3 }, // A4
    { midi: 71, startSec: 0.4, endSec: 1.4 }, // B4
    { midi: 74, startSec: 0.5, endSec: 1.5 }, // D5
    { midi: 76, startSec: 0.6, endSec: 1.6 }, // E5
    { midi: 86, startSec: 0.7, endSec: 1.7 }, // D6
  ];
  const assigned = pianoRoll.assignFretPositions(notes, dropDTuning, 0, false, 22);
  assert.equal(assigned.length, notes.length);
  const stringsUsed = new Set();
  for (let i = 0; i < assigned.length; i++) {
    const pos = assigned[i];
    assert.ok(pos, `expected fret assignment for note ${i}`);
    assert.equal(dropDTuning[pos.stringNumber - 1] + pos.fret, notes[i].midi);
    stringsUsed.add(pos.stringNumber);
  }
  assert.ok(stringsUsed.size >= 3, `expected >= 3 strings used, got ${[...stringsUsed]}`);

  // Even when backend string numbers match the tuning, colliding notes on the
  // same string are re-voiced onto a free string.
  const colliding = [
    { midi: 64, startSec: 0.0, endSec: 0.8, stringNumber: 1, fret: 0 },
    { midi: 67, startSec: 0.1, endSec: 0.9, stringNumber: 1, fret: 3 },
    { midi: 69, startSec: 0.2, endSec: 1.0, stringNumber: 1, fret: 5 },
  ];
  const revoiced = pianoRoll.assignFretPositions(colliding, dropDTuning, 0, true, 22);
  const revoicedStrings = new Set(revoiced.map((p) => p?.stringNumber));
  assert.equal(revoicedStrings.size, 3);
  for (let i = 0; i < revoiced.length; i++) {
    assert.equal(dropDTuning[revoiced[i].stringNumber - 1] + revoiced[i].fret, colliding[i].midi);
  }
});

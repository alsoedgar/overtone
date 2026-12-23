import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const server = await createServer({ root: fileURLToPath(new URL('.', import.meta.url)), configFile: false, optimizeDeps: { noDiscovery: true, include: [] }, server: { middlewareMode: true }, appType: 'custom' });
const livePitch = await server.ssrLoadModule('/src/livePitch.ts').finally(() => server.close());
const { formatPositionLabel: label, formatPositionShort: short } = livePitch;

test('piano label', () => assert.equal(label(null, 'piano', 0), 'Piano'));
test('piano short label', () => assert.equal(short(null, 'piano'), 'Piano'));
test('vocal label', () => assert.equal(label(null, 'vocals', 0), 'Vocal'));
test('vocal short label', () => assert.equal(short(null, 'vocals'), 'Vox'));
test('unknown label', () => assert.equal(label(null, 'oboe', 0), 'Unknown'));
test('unknown short label', () => assert.equal(short(null, 'oboe'), '?'));
test('guitar out of range', () => assert.equal(label(null, 'guitar', 0), 'Out of range'));
test('guitar short out of range', () => assert.equal(short(null, 'guitar'), '--'));
const pos = { stringNumber: 2, fret: 7, dispFret: 5, belowCapo: false };
test('guitar position', () => assert.equal(label(pos, 'guitar', 0), 'Str 2 Fret 7'));
test('guitar position with capo', () => assert.equal(label(pos, 'guitar', 2), 'Str 2 Fret 5 (neck 7)'));
test('guitar short position', () => assert.equal(short(pos, 'guitar'), 'S2 F5'));
const below = { ...pos, fret: 1, dispFret: 0, belowCapo: true };
test('below capo position', () => assert.equal(label(below, 'guitar', 2), 'Str 2 Fret 1 (below capo)'));
test('below capo short position', () => assert.equal(short(below, 'guitar'), 'S2 F1*'));
test('full and all labels', () => {
  assert.equal(label(null, 'full', 0), 'Full mix');
  assert.equal(label(null, 'all', 0), 'Full mix');
  assert.equal(short(null, 'full'), 'All');
  assert.equal(short(null, 'all'), 'All');
});

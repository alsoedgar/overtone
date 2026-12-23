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
const [{ spotifyEmbedUrl }, { captionAt, parseLrc, formatLrc }] = await Promise.all([
  server.ssrLoadModule('/src/api.ts'),
  server.ssrLoadModule('/src/captions.ts'),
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

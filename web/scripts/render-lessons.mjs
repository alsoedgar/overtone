// Offline authoring only. The player ships with the finished WebM files.
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { build } from 'vite';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_CORE_PATH || 'playwright-core');
const path = name => fileURLToPath(new URL(name, import.meta.url));
const local = path('../../tools/ffmpeg/bin/ffmpeg.exe');
const ffmpeg = process.env.FFMPEG || (existsSync(local) ? local : 'ffmpeg');
const scratch = path('../../out/lesson-films/');
const output = path('../public/lessons/');
const fps = 24;
const args = process.argv.slice(2);
const ids = args.filter(arg => !arg.startsWith('--'));

function run(options) {
  const proc = spawn(ffmpeg, ['-hide_banner', '-loglevel', 'error', '-y', ...options],
    { windowsHide: true, stdio: ['pipe', 'ignore', 'inherit'] });
  return { input: proc.stdin, done: once(proc, 'close') };
}

async function render(page, index, id, seconds) {
  const { input, done } = run(['-framerate', String(fps), '-f', 'image2pipe', '-c:v', 'mjpeg',
    '-i', 'pipe:0', '-an', '-pix_fmt', 'yuv420p', '-c:v', 'libvpx-vp9', '-crf', '24', '-b:v', '0',
    '-threads', '6', '-row-mt', '1', '-tile-columns', '2', '-deadline', 'realtime', '-cpu-used', '6', '-g', String(2 * fps),
    scratch + id + '.webm']);
  try {
    for (let n = 0; n < seconds * fps; n++) {
      const frame = await page.evaluate(([i, t]) => Film.frame(i, t), [index, n / fps]);
      if (!input.write(Buffer.from(frame, 'base64'))) await once(input, 'drain');
      if ((n + 1) % (fps * 12) === 0) console.log(id, (n + 1) / fps, 'seconds');
    }
  } finally {
    input.end();
  }
  if ((await done)[0]) throw new Error('Video encoding failed for ' + id);
}

async function mix({ id, steps }) {
  const { samples, rate } = await import('./lesson-audio.mjs');
  const stamp = i => '00:00:' + String(i * 6).padStart(2, '0') + '.000';
  const cues = steps.flatMap(([, a, b]) => [a, b]).map((line, i) =>
    stamp(i) + ' --> ' + stamp(i + 1) + '\n' + line);
  const captions = scratch + id + '.vtt';
  writeFileSync(captions, 'WEBVTT\n\n' + cues.join('\n\n') + '\n');
  const pcm = samples(id);
  const { input, done } = run(['-i', scratch + id + '.webm', '-f', 'f32le', '-ar', String(rate),
    '-ac', '1', '-i', 'pipe:0', '-i', captions, '-map', '0:v', '-map', '1:a', '-map', '2:s',
    '-c:v', 'copy', '-c:a', 'libopus', '-b:a', '64k', '-c:s', 'webvtt',
    '-metadata:s:s:0', 'language=eng', output + id + '.webm']);
  input.end(Buffer.from(pcm.buffer));
  if ((await done)[0]) throw new Error('Mix failed for ' + id);
}

mkdirSync(scratch, { recursive: true });
mkdirSync(output, { recursive: true });
const result = await build({
  configFile: false, logLevel: 'error', build: {
    write: false, lib: { entry: path('./film.ts'), formats: ['iife'], name: 'Film' },
  },
});
const browser = await chromium.launch({ headless: true });
try {
  const page = await browser.newPage({ deviceScaleFactor: 1 });
  await page.addScriptTag({ content: result[0].output[0].code });
  const films = await page.evaluate(() => Film.films);
  for (const [index, film] of films.entries()) {
    if (ids.length && !ids.includes(film.id)) continue;
    if (!args.includes('--mix-only')) await render(page, index, film.id, film.steps.length * 12);
    if (!args.includes('--video-only')) await mix(film);
  }
} finally {
  await browser.close();
}


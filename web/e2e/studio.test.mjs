import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { createInterface } from 'node:readline';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../', import.meta.url));
const device = process.env.OVERTONE_E2E_DEVICE || 'cpu';
const gpuProviders = ['CUDA', 'DML', 'ROCM', 'CoreML'];

function stereoWav() {
  const rate = 22050;
  const frames = 3 * rate;
  const wav = Buffer.alloc(44 + frames * 4);
  wav.write('RIFF');
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(2, 22);
  wav.writeUInt32LE(rate, 24);
  wav.writeUInt32LE(rate * 4, 28);
  wav.writeUInt16LE(4, 32);
  wav.writeUInt16LE(16, 34);
  wav.write('data', 36);
  wav.writeUInt32LE(wav.length - 44, 40);
  for (let frame = 0; frame < frames; frame++) {
    const t = frame / rate;
    const phase = Math.PI * 2 * t;
    const bass = Math.sin(110 * phase) * 5000;
    const lead = Math.sin((t < 1.5 ? 440 : 523.25) * phase) * 8000;
    const chord = Math.sin(659.25 * phase) * 4000;
    wav.writeInt16LE(Math.round(lead + bass + chord), 44 + 4 * frame);
    wav.writeInt16LE(Math.round(lead + bass), 46 + 4 * frame);
  }
  return wav;
}

async function startServer(t) {
  const env = { ...process.env };
  if (device === 'cpu') env.OVERTONE_ONNX_DEVICE = 'cpu';
  else delete env.OVERTONE_ONNX_DEVICE;
  const binary = resolve(root, env.OVERTONE_BIN || (process.platform === 'win32'
    ? 'build-msvc/cli/Release/overtone.exe' : 'build/cli/overtone'));
  assert.ok(existsSync(binary), 'Set OVERTONE_BIN to the Studio executable');
  assert.ok(existsSync(resolve(root, 'web/dist/index.html')), 'Build the production web app first');
  // Ask the OS to bind an unused loopback port. Never attach to an existing session.
  const child = spawn(binary, ['serve', '--port', '0', '--no-open', '--no-ytdlp',
    '--sep', 'hpss', '--transcribe', 'poly'], { cwd: root, env, windowsHide: true });
  const lines = createInterface({ input: child.stdout });
  child.stderr.on('data', data => t.diagnostic(String(data).trim()));
  t.after(async () => {
    lines.close();
    if (child.exitCode !== null || child.signalCode) return;
    const exit = once(child, 'exit');
    child.stdin.end('\n');
    const timer = setTimeout(() => child.kill('SIGKILL'), 5000);
    try {
      await exit;
    } finally {
      clearTimeout(timer);
    }
  });
  const timer = setTimeout(() => lines.close(), 30_000);
  try {
    for await (const line of lines) {
      const match = /Studio UI running at (http:\/\/127\.0\.0\.1:\d+\/)/.exec(line);
      if (match) return match[1];
    }
  } finally {
    clearTimeout(timer);
  }
  throw new Error('Studio did not announce its loopback URL');
}

async function analyze(page, action, trigger) {
  const [response] = await Promise.all([
    page.waitForResponse(r => new URL(r.url()).pathname === '/api/' + action &&
      r.request().method() === 'POST', { timeout: 120_000 }),
    trigger(),
  ]);
  if (!response.ok()) assert.fail(action + ' failed: ' + await response.text());
  const result = await response.json();
  await page.waitForFunction(rev => {
    const audio = document.querySelector('#audioEl');
    if (!audio || audio.readyState < 1 || !audio.currentSrc) return false;
    return new URL(audio.currentSrc).searchParams.get('g') === String(rev);
  }, result.session_rev);
  const status = await (await page.request.get('/api/status')).json();
  assert.equal(status.session_rev, result.session_rev);
  assert.equal(status.duration_sec, 3);
  assert.equal(status.track_title, result.track_title);
  return status;
}

async function reanalyze(page, previous, separator, transcriber) {
  const settings = page.locator('[data-drawer="settings"]');
  if (!await page.locator('#settings').isVisible()) await settings.click();
  await page.selectOption('#selSeparator', separator);
  await page.selectOption('#selTranscriber', transcriber);
  const status = await analyze(page, 'reanalyze', () => page.click('#btnReanalyze'));
  assert.ok(status.session_rev > previous.session_rev);
  assert.equal(status.separator, separator);
  assert.equal(status.transcriber, transcriber);
  const stale = await page.request.get('/api/audio?stem=bass&g=' + previous.session_rev, {
    headers: { Range: 'bytes=0-43' },
  });
  assert.equal(stale.status(), 409, 'The old track revision must no longer be playable');
  if (await page.locator('#settings').isVisible()) await settings.click();
  return status;
}

async function checkProviders(page, status, t) {
  const pipeline = status.pipeline_info;
  assert.equal(status.onnx_cpu_forced, device === 'cpu');
  if (device === 'cpu' && status.onnx_compiled) {
    assert.equal(status.onnx_candidate_provider, 'CPU');
  }
  const active = new Set();
  let sawFallback = false;
  for (const stage of ['separator', 'transcriber']) {
    const provider = pipeline[stage + '_provider'];
    const fallback = pipeline[stage + '_fallback_from'];
    assert.equal(await page.getAttribute('#engineBadge', 'data-' + stage + '-provider'), provider);
    if (status[stage] === 'onnx') {
      assert.ok(['CPU', ...gpuProviders].includes(provider), stage + ' did not run');
      active.add(provider);
    }
    if (status[stage] !== 'onnx' || device === 'cpu') assert.equal(provider, 'CPU');
    if (device === 'cpu') {
      assert.equal(fallback, 'none', stage + ' must not fall back in cpu mode');
    }
    if (fallback !== 'none') {
      assert.ok(gpuProviders.includes(fallback) && device !== 'cpu');
      assert.equal(status[stage], 'onnx');
      assert.notEqual(provider, fallback);
      sawFallback = true;
    }
    t.diagnostic(status[stage] + ' used ' + provider + ', fallback from ' + fallback);
  }
  const badgeIsGpu = await page.locator('#engineBadge').evaluate(el => el.classList.contains('is-gpu'));
  assert.equal(badgeIsGpu, gpuProviders.includes(pipeline.separator_provider),
    '#engineBadge is-gpu class must match separator_provider');
  const expected = active.size > 1 ? 'mixed' : [...active][0] || 'none';
  assert.equal(status.onnx_provider, expected);
  assert.equal(pipeline.provider, expected);
  if (device === 'gpu' && active.size > 0) {
    const anyActiveGpu = [...active].some(p => gpuProviders.includes(p));
    assert.ok(anyActiveGpu || status.onnx_gpu_available === true,
      'gpu mode requires onnx_gpu_available or at least one ONNX stage on a GPU provider');
    if (!anyActiveGpu) {
      assert.ok(sawFallback, 'all ONNX stages ran on CPU in gpu mode without a logged GPU fallback');
    }
  }
  if (expected === 'CPU') assert.match(await page.textContent('#stOnnxLabel'), /CPU/);
  if (sawFallback) assert.match(await page.textContent('#stOnnxLabel'), /fallback/);
}

async function checkSeparatedAudio(page, status, t) {
  // A failed accelerator can return success with all zeros. Because Other
  // gets the residual, a reconstruction check alone cannot catch this.
  let mixPower = 0;
  let namedPower = 0;
  for (const stem of status.stems.filter(name => name !== 'other')) {
    const response = await page.request.get('/api/audio?stem=' + stem + '&g=' + status.session_rev);
    assert.equal(response.status(), 200);
    const wav = await response.body();
    assert.equal(wav.toString('ascii', 0, 4), 'RIFF');
    assert.equal(wav.readUInt16LE(34), 16);
    assert.equal(wav.length, 44 + 3 * 22050 * 2 * 2);
    let power = 0;
    for (let i = 44; i < wav.length; i += 2) power += wav.readInt16LE(i) ** 2;
    if (stem === 'mix') mixPower = power;
    else namedPower += power;
  }
  assert.ok(mixPower > 0);
  const relative = 10 * Math.log10(namedPower / mixPower);
  t.diagnostic('Named stems relative to mix: ' + relative.toFixed(1) + ' dB');
  assert.ok(relative > -40, 'ONNX left all meaningful audio in Other');
}

async function checkPlayback(page, rev) {
  await page.click('#view-karaoke');
  const bass = page.waitForResponse(response => {
    const url = new URL(response.url());
    return url.pathname === '/api/audio' && url.searchParams.get('stem') === 'bass' &&
      response.status() === 206 && response.request().headers().range?.startsWith('bytes=0-');
  });
  await page.click('[aria-label="Solo bass"]');
  assert.equal((await bass).headers().etag, '"' + rev + '-bass"');
  await page.click('#btnPlay');
  await page.waitForFunction(() => {
    const audio = document.querySelector('#audioEl');
    return audio.muted && !audio.paused && audio.currentTime > 0.1 &&
      document.querySelector('.sing-message').textContent === 'Custom mix';
  });
  await page.click('#btnPlay');
  await page.click('.sing-reset');
  await page.waitForFunction(() => {
    const audio = document.querySelector('#audioEl');
    return audio.paused && !audio.muted;
  });
  await page.click('#view-analysis');
}

test('How it works plays local films alongside independent challenges and free play', async t => {
  const require = createRequire(import.meta.url);
  const { chromium } = require(process.env.PLAYWRIGHT_CORE_PATH || 'playwright-core');
  const browser = await chromium.launch({ headless: true });
  t.after(() => browser.close());
  const url = await startServer(t);
  const page = await browser.newPage({ baseURL: url });
  page.setDefaultTimeout(10_000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', route => route.request().url().startsWith(url) ?
    route.continue() : route.abort());
  const media = [];
  page.on('request', req => {
    if (req.url().endsWith('.webm')) media.push(req.url());
  });
  await page.goto(url);
  assert.equal(media.length, 0);
  await page.click('#studioTools [data-view="learn"]');
  const lesson = page.locator('#learn');
  const topics = lesson.locator('.learn-index button');
  const steps = lesson.locator('.learn-steps button');
  const time = lesson.getByRole('slider', { name: 'Lesson time' });
  const value = lesson.locator('#learnValue');
  const video = lesson.locator('video');
  const lab = lesson.locator('.learn-challenge');
  const free = lesson.getByRole('button', { name: 'Free play' });
  const picture = () => lesson.locator('.learn-lab canvas').evaluate(canvas => canvas.toDataURL());
  const frameAt = async seconds => {
    await time.fill(String(seconds));
    await page.waitForFunction(t => {
      const v = document.querySelector('#learn video');
      return !v.seeking && v.readyState >= 2 && Math.abs(v.currentTime - t) < .03;
    }, seconds);
    return video.evaluate(v => {
      const canvas = document.createElement('canvas');
      canvas.width = 240;
      canvas.height = 144;
      canvas.getContext('2d').drawImage(v, 0, 0, 240, 144);
      return canvas.toDataURL();
    });
  };
  const dragScene = async (x, y, delta) => {
    const canvas = lesson.locator('canvas.can-drag');
    await canvas.scrollIntoViewIfNeeded();
    const box = await canvas.boundingBox();
    const scale = box.width / 640;
    await page.mouse.move(box.x + scale * x, box.y + scale * y);
    await page.mouse.down();
    await page.mouse.move(box.x + scale * (x + delta), box.y + scale * y, { steps: 5 });
    await page.mouse.up();
  };
  const revision = async () => (await (await page.request.get('/api/status')).json()).session_rev;
  const original = await revision();
  const pause = lesson.getByRole('button', { name: 'Pause lesson' });
  const examples = lesson.getByRole('group', { name: 'Example settings' }).getByRole('button');
  const move = (name, target) => lab.getByRole('slider', { name }).fill(String(target));
  const click = name => lab.getByRole('button', { name, exact: true }).click();
  const solve = [
    async r => {
      if (r === 0) await click('Hear mix');
      await move('Voice', [0, 100, 50][r]);
      await move('Drums', [100, 0, 75][r]);
    },
    async r => {
      if (r === 0) {
        await click('Hear target');
        const graph = lab.locator('.lab-display');
        const box = await graph.boundingBox();
        await page.mouse.move(box.x + box.width * 158 / 340, box.y + 60);
        await page.mouse.down();
        await page.mouse.move(box.x + box.width * 202 / 340, box.y + 60, { steps: 4 });
        await page.mouse.up();
      } else await move('Your pitch', [440, 550, 385][r]);
    },
    async r => {
      for (const i of [[2, 5, 7], [1, 4, 6, 8], [2, 3, 5, 8]][r]) await click('Slice ' + i + ', drum hit');
      await click('Hear result');
    },
    async r => {
      if (r === 0) {
        await click('B, open string');
        assert.match(await lab.innerText(), /You played B/);
      }
      await click(['B, fret 1', 'High E, fret 3', 'G, fret 2'][r]);
    },
    async () => {
      await move('Step size', 80);
      for (let step = 0; step < 3; step++) await click('Train one step');
    },
    async r => {
      await move('Shift clip', [3, 5, 2][r]);
      await click('Compare timing');
    },
  ];
  assert.equal(await topics.count(), 6);
  for (const [i, topic] of (await topics.all()).entries()) {
    if (i) await topic.click();
    await page.waitForFunction(() => document.querySelector('#learn video').readyState >= 2);
    assert.ok(await video.evaluate(v => v.paused && v.videoWidth === 1280 && Math.abs(v.duration - 48) < .05));
    assert.equal(await time.inputValue(), '0');
    await lesson.getByRole('button', { name: 'Play lesson' }).click();
    await page.waitForFunction(() => document.querySelector('#learn video').currentTime > .12);
    await lesson.getByRole('button', { name: 'Mute lesson' }).click();
    assert.ok(await video.evaluate(v => v.muted));
    await lesson.getByRole('button', { name: 'Unmute lesson' }).click();
    const started = await video.evaluate(v => v.currentTime);
    for (let round = 0; round < 3; round++) {
      assert.equal(await lab.locator('.lab-round').innerText(), 'Round ' + (round + 1) + ' / 3');
      await solve[i](round);
      await click(round === 2 ? 'Play again' : 'Next round →');
    }
    assert.ok(await video.evaluate((v, start) => !v.paused && v.currentTime > start && !v.muted &&
      (!('webkitAudioDecodedByteCount' in v) || v.webkitAudioDecodedByteCount > 0), started));
    await free.click();
    await pause.click();
    const initialFrame = await frameAt(1);
    assert.ok(await frameAt(4) !== initialFrame, 'animation inside the first caption');
    assert.ok(await frameAt(1) === initialFrame, 'seeking restores the same frame');
    const initial = await picture();
    await value.press(await value.inputValue() === '0' ? 'End' : 'Home');
    assert.ok(await picture() !== initial, await topic.textContent());
    assert.equal(await examples.count(), 3);
    const preset = examples.nth(1);
    await preset.click();
    assert.equal(await preset.getAttribute('aria-pressed'), 'true');
    assert.equal(await value.getAttribute('aria-valuetext'), await lesson.locator('output').innerText());
    const captions = new Set();
    for (const [i, step] of (await steps.all()).entries()) {
      await step.click();
      assert.equal(await step.getAttribute('aria-pressed'), 'true');
      assert.equal(await time.inputValue(), String(i * 12));
      captions.add(await lesson.locator('figcaption').innerText());
      await time.fill(String(i * 12 + 6));
      captions.add(await lesson.locator('figcaption').innerText());
    }
    assert.equal(captions.size, 8);
    const feedback = lesson.locator('.learn-check p');
    assert.equal(await feedback.innerText(), '');
    const results = [];
    for (const choice of await lesson.locator('.learn-check button').all()) {
      await choice.click();
      results.push(await feedback.innerText());
    }
    assert.ok(results.some(text => text.startsWith('Correct.')));
    assert.ok(results.some(text => text.startsWith('Try again.')));
  }
  assert.equal(media.length, 6);
  await steps.nth(2).click();
  await value.press('Home');
  await dragScene(115, 124, 114);
  assert.equal(await value.inputValue(), '3');
  assert.equal(await examples.nth(1).getAttribute('aria-pressed'), 'true');
  await lesson.getByLabel('Lesson speed').selectOption('0.5');
  await time.fill('47.9');
  await lesson.getByRole('button', { name: 'Play lesson' }).click();
  await lesson.getByRole('button', { name: 'Replay lesson' }).waitFor();
  assert.equal(await time.inputValue(), '48');
  await value.press('Home');
  for (let i = 0; i < 3; i++) await value.press('ArrowRight');
  assert.match(await lesson.locator('#learnHint').innerText(), /line up/);
  await time.press('End');
  await lesson.getByRole('button', { name: 'Replay lesson' }).click();
  await page.waitForFunction(() => {
    const elapsed = document.querySelector('.learn-controls input').valueAsNumber;
    return elapsed > 0 && elapsed < 8;
  });
  await lesson.getByRole('button', { name: 'Pause lesson' }).click();
  await lesson.getByRole('button', { name: 'Play lesson' }).click();
  await page.click('#view-analysis');
  await page.click('#view-learn');
  await lesson.getByRole('button', { name: 'Play lesson' }).waitFor();
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.setViewportSize({ width: 360, height: 800 });
  await page.click('#nightMode');
  await topics.nth(1).click();
  await lesson.getByRole('button', { name: 'Play lesson' }).waitFor();
  assert.equal(await time.inputValue(), '0');
  await steps.last().click();
  await free.click();
  const peaks = await picture();
  await examples.last().click();
  assert.equal(await value.inputValue(), '660');
  assert.ok(await picture() !== peaks);
  await dragScene(539, 210, -249);
  assert.equal(await value.inputValue(), '330');
  assert.equal(await examples.first().getAttribute('aria-pressed'), 'true');
  if (await page.evaluate(() => document.fullscreenEnabled)) {
    await lesson.getByRole('button', { name: 'Full screen' }).click();
    await page.locator('#learn figure:fullscreen').waitFor();
    assert.ok(await lesson.locator('.learn-film canvas').isVisible());
    await lesson.getByRole('button', { name: 'Exit full screen' }).click();
    await page.locator('#learn figure:fullscreen').waitFor({ state: 'detached' });
  }
  await lesson.locator('.learn-lab').getByText('Hear both').click();
  const poster = () => lesson.locator('.learn-film canvas').evaluate(canvas => canvas.toDataURL());
  const still = await poster();
  await time.press('ArrowRight');
  assert.ok(await poster() === still);
  await lesson.getByRole('button', { name: 'Show animation' }).click();
  await lesson.locator('.learn-film video').waitFor({ state: 'visible' });
  await lesson.getByRole('button', { name: 'Show still frames' }).click();
  await lesson.locator('.learn-film canvas').waitFor({ state: 'visible' });
  assert.ok(await lesson.evaluate(el => el.scrollWidth <= el.clientWidth));
  await lesson.getByText('Processing time', { exact: true }).click();
  assert.match(await lesson.locator('ul').innerText(), /2\.75 s/);
  await lesson.locator('.learn-next').click();
  assert.equal(await topics.nth(2).getAttribute('aria-pressed'), 'true');
  // A missing WebM must still play the animated film and its audio.
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.route('**/lessons/training.webm', route => route.abort(), { times: 1 });
  await topics.nth(4).click();
  await page.waitForFunction(() => {
    const v = document.querySelector('#learn video');
    return v.readyState >= 2 && v.hidden && v.duration >= 47.9;
  });
  const fallback = await poster();
  await lab.getByText('Train one step').click();
  assert.match(await lab.innerText(), /5 tries left/);
  await lesson.getByRole('button', { name: 'Play lesson' }).click();
  await page.waitForFunction(() => document.querySelector('#learn video').currentTime > .5);
  assert.notEqual(await poster(), fallback);
  await pause.click();
  assert.equal(await revision(), original);
  assert.deepEqual(errors, []);
});

test('Studio imports, remixes and reanalyzes on the selected device', { timeout: 240_000 }, async t => {
  assert.ok(['auto', 'cpu', 'gpu'].includes(device), 'OVERTONE_E2E_DEVICE must be auto, cpu or gpu');
  const require = createRequire(import.meta.url);
  const { chromium } = require(process.env.PLAYWRIGHT_CORE_PATH || 'playwright-core');
  // The browser compositor and native model sessions select devices separately.
  const browser = await chromium.launch({ headless: true, args: device === 'cpu' ? ['--disable-gpu'] : [] });
  t.after(() => browser.close());
  const url = await startServer(t);
  const page = await browser.newPage({ baseURL: url });
  page.setDefaultTimeout(15_000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  // No external resources, user profiles, speech downloads or public links.
  await page.route('**/*', route => route.request().url().startsWith(url) ?
    route.continue() : route.abort());
  await Promise.all([page.waitForResponse('**/api/tracks'), page.goto(url)]);
  await page.click('[data-drawer="settings"]');
  await page.uncheck('#autoLyrics');
  await page.uncheck('#onlineLyrics');
  await page.click('[data-drawer="settings"]');
  const initial = await analyze(page, 'upload', () => page.setInputFiles('#fileInput', {
    name: 'stereo.wav', mimeType: 'audio/wav', buffer: stereoWav(),
  }));
  assert.equal(initial.separator, 'hpss');
  assert.equal(initial.transcriber, 'poly');
  await page.locator('#view-analysis[aria-pressed="true"]').waitFor();
  await checkProviders(page, initial, t);
  await checkPlayback(page, initial.session_rev);
  const compact = await reanalyze(page, initial, 'unet', 'cnn');
  await checkProviders(page, compact, t);
  const sep = compact.onnx_sep_available;
  const tr = compact.onnx_transcribe_available;
  assert.equal(sep, compact.onnx_compiled && compact.onnx_sep_model_found);
  assert.equal(tr, compact.onnx_compiled && compact.onnx_transcribe_model_found);
  assert.equal(await page.locator('#selSeparator option[value="onnx"]').isDisabled(), !sep);
  assert.equal(await page.locator('#selTranscriber option[value="onnx"]').isDisabled(), !tr);
  if (device === 'gpu') assert.ok(sep || tr, 'GPU coverage requires an ONNX model');
  let selected = compact;
  if (sep || tr) {
    selected = await reanalyze(page, compact, sep ? 'onnx' : 'unet', tr ? 'onnx' : 'cnn');
    await checkProviders(page, selected, t);
    if (sep) await checkSeparatedAudio(page, selected, t);
    await checkPlayback(page, selected.session_rev);
  }
  const restored = await reanalyze(page, selected, 'hpss', 'poly');
  await checkPlayback(page, restored.session_rev);
  await checkProviders(page, restored, t);
  assert.deepEqual(errors, []);
});

test('Studio reports consistent status initially, after clear, and across reload', { timeout: 120_000 }, async t => {
  assert.ok(['auto', 'cpu', 'gpu'].includes(device), 'OVERTONE_E2E_DEVICE must be auto, cpu or gpu');
  const require = createRequire(import.meta.url);
  const { chromium } = require(process.env.PLAYWRIGHT_CORE_PATH || 'playwright-core');
  const browser = await chromium.launch({ headless: true, args: device === 'cpu' ? ['--disable-gpu'] : [] });
  t.after(() => browser.close());
  const url = await startServer(t);
  const page = await browser.newPage({ baseURL: url });
  page.setDefaultTimeout(15_000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', route => route.request().url().startsWith(url) ?
    route.continue() : route.abort());
  await Promise.all([page.waitForResponse('**/api/status'), page.goto(url)]);

  // Initial demo session uses built-in CPU backends (--sep hpss --transcribe poly)
  // and must never claim GPU acceleration or active ONNX execution.
  const initialStatus = await (await page.request.get('/api/status')).json();
  await checkProviders(page, initialStatus, t);
  assert.equal(initialStatus.onnx_provider, 'none');
  assert.equal(initialStatus.pipeline_info.provider, 'none');

  const assertIdleState = async (phase) => {
    const status = await (await page.request.get('/api/status')).json();
    assert.equal(status.duration_sec, 0, phase + ': duration_sec must be 0');
    assert.equal(status.pipeline_info.separator_provider, 'none', phase + ': separator_provider must be none');
    assert.equal(status.pipeline_info.transcriber_provider, 'none', phase + ': transcriber_provider must be none');
    assert.equal(status.pipeline_info.provider, 'none', phase + ': pipeline_info.provider must be none');
    assert.equal(status.onnx_provider, 'none', phase + ': onnx_provider must be none');
    await page.waitForFunction(() => {
      const badge = document.querySelector('#engineBadge');
      return badge && badge.dataset.separatorProvider === 'none' &&
        badge.dataset.transcriberProvider === 'none';
    });
    const badgeIsGpu = await page.locator('#engineBadge').evaluate(el => el.classList.contains('is-gpu'));
    assert.equal(badgeIsGpu, false, phase + ': #engineBadge must not have is-gpu when idle');
    assert.match(await page.textContent('#engineBadge'), /Idle/, phase + ': #engineBadge text must show Idle');
    t.diagnostic(phase + ': idle verified (badge="' + await page.textContent('#engineBadge') + '")');
    return status;
  };

  await page.click('[data-drawer="settings"]');
  await page.uncheck('#autoLyrics');
  await page.uncheck('#onlineLyrics');
  await page.click('[data-drawer="settings"]');

  const analyzed = await analyze(page, 'upload', () => page.setInputFiles('#fileInput', {
    name: 'stereo.wav', mimeType: 'audio/wav', buffer: stereoWav(),
  }));
  await checkProviders(page, analyzed, t);

  await page.click('#view-library');
  // Clearing removes the active track; when a previous track (e.g. demo)
  // remains in the session library, clear again until the session is empty.
  for (let i = 0; i < 5; i++) {
    const [clearResp] = await Promise.all([
      page.waitForResponse(r => new URL(r.url()).pathname === '/api/clear' &&
        r.request().method() === 'POST', { timeout: 30_000 }),
      page.click('#btnClearTrack'),
    ]);
    assert.ok(clearResp.ok(), '/api/clear failed: ' + await clearResp.text());
    const cleared = await clearResp.json();
    if (cleared.duration_sec === 0) break;
  }
  await assertIdleState('after clear');

  await Promise.all([page.waitForResponse('**/api/status'), page.reload()]);
  await assertIdleState('after reload');
  assert.deepEqual(errors, []);
});

test('Studio navigation, import, search and mixer work across desktop, tablet and phone', async t => {
  const require = createRequire(import.meta.url);
  const { chromium } = require(process.env.PLAYWRIGHT_CORE_PATH || 'playwright-core');
  const browser = await chromium.launch({ headless: true });
  t.after(() => browser.close());
  const url = await startServer(t);
  const page = await browser.newPage({ baseURL: url, viewport: { width: 1366, height: 768 } });
  page.setDefaultTimeout(8000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', route => route.request().url().startsWith(url) ?
    route.continue() : route.abort());
  await page.goto(url);
  await page.locator('.track-chip-title').first().waitFor({ state: 'attached' });
  const track = await page.locator('.track-chip-title').first().innerText();
  const active = async name => {
    await page.locator('#view-' + name + '[aria-pressed="true"]').waitFor({ state: 'attached' });
    if (name !== 'home') await page.locator('[data-screen="' + name + '"]').waitFor();
  };
  const fits = () => page.evaluate(() =>
    document.documentElement.scrollWidth <= innerWidth &&
    ['.topbar', '.transport', '.workspace'].every(selector => {
      const element = document.querySelector(selector);
      return element.scrollWidth <= element.clientWidth + 1;
    }));
  await active('home');
  assert.equal(await page.locator('#studioTools .tool-art svg:visible').count(), 7);
  assert.equal(await page.locator('#studioTools img').count(), 0);
  assert.equal(await page.locator('#nightMode').getAttribute('aria-pressed'), 'true');
  await page.click('#nightMode');
  await page.reload();
  assert.equal(await page.locator('#nightMode').getAttribute('aria-pressed'), 'false');
  await page.click('#nightMode');
  await page.click('#showLink');
  await page.fill('#urlInput', 'https://example.test/demo.wav');
  assert.ok(await page.locator('#chkRights').isVisible());
  await page.fill('#urlInput', 'https://open.spotify.com/track/1234567890123456789012');
  assert.equal(await page.locator('#btnUrlGo').innerText(), 'Add to library');
  assert.ok(!await page.locator('#chkRights').isVisible());
  await page.keyboard.press('Escape');
  assert.ok(!await page.locator('#linkPanel').isVisible());

  await page.keyboard.press('Control+k');
  await page.fill('#searchInput', 'fretboard');
  await page.keyboard.press('ArrowDown');
  await page.keyboard.press('Enter');
  await active('keys');
  await page.click('#view-library');
  await active('library');
  await page.click('#searchLibrary');
  await page.fill('#searchInput', 'no-such-title');
  assert.equal(await page.locator('#searchResults button').count(), 0);
  await page.fill('#searchInput', track);
  await page.keyboard.press('Enter');
  await active('analysis');
  assert.equal(await page.locator('#trackTitle').innerText(), track);
  await page.goBack();
  await active('library');
  await page.goForward();
  await active('analysis');
  await page.click('[data-drawer="sources"]');
  assert.ok(await page.locator('#urlInput').isVisible());
  await page.keyboard.press('Escape');
  assert.ok(!await page.locator('#sources').isVisible());

  await page.setViewportSize({ width: 768, height: 960 });
  assert.ok(await fits(), 'Tablet rail must fit');
  await page.click('#view-karaoke');
  await active('karaoke');
  const mute = page.getByRole('button', { name: 'Mute bass' });
  const bass = page.getByRole('slider', { name: 'bass volume' });
  await mute.click();
  assert.equal(await mute.getAttribute('aria-pressed'), 'true');
  assert.equal(await bass.inputValue(), '0');
  await mute.click();
  assert.equal(await bass.inputValue(), '100');
  await page.setViewportSize({ width: 360, height: 800 });
  await page.click('#openMenu');
  await page.click('#view-captions');
  await active('captions');
  assert.ok(!await page.locator('#studioNav').isVisible());
  await page.click('.lyrics-empty button');
  assert.ok(await page.locator('#captionTrack').isVisible());
  await page.click('#openMenu');
  await page.click('#view-home');
  await active('home');
  assert.ok(await fits(), 'Mobile workspace must fit');
  assert.ok(await page.locator('.transport-main').evaluate(el => el.clientHeight < 50),
    'Playback controls must remain on one row');
  assert.deepEqual(errors, []);
});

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
      response.status() === 206 && response.request().headers().range?.startsWith('bytes=44-');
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

  await page.click('[data-drawer="library"]');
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

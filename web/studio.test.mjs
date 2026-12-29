import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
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
  pcm,
  { StemMixer, decodePcm16 },
  { describeDevices },
  { projectTone },
  { trainingGuess },
  { lessons },
  { rate, Signals },
] = await Promise.all([
  server.ssrLoadModule('/src/api.ts'),
  server.ssrLoadModule('/src/captions.ts'),
  server.ssrLoadModule('/src/scoreTiming.ts'),
  server.ssrLoadModule('/src/synth.ts'),
  server.ssrLoadModule('/src/pianoRoll.ts'),
  server.ssrLoadModule('/src/pcm.ts'),
  server.ssrLoadModule('/src/stemMixer.ts'),
  server.ssrLoadModule('/src/devices.ts'),
  server.ssrLoadModule('/src/lessonSignals.ts'),
  server.ssrLoadModule('/src/lessonScenes.ts'),
  server.ssrLoadModule('/src/lessons.ts'),
  server.ssrLoadModule('/src/lessonSounds.ts'),
]).finally(() => server.close());

test('the frequency lesson recovers both tones and moves only the chosen tone', () => {
  for (const high of [330, 440, 660]) {
    const match = projectTone(high, 220);
    assert.ok(Math.abs(match.strength - 1) < 1e-8);
    assert.ok(Math.abs(match.x) < 1e-8);
    assert.ok(Math.abs(match.y + .5) < 1e-8);
    assert.ok(Math.abs(projectTone(high, high).strength - .65) < 1e-8);
    assert.ok(projectTone(high, 165).strength < 1e-8);
  }
  assert.ok(projectTone(660, 440).strength < 1e-8);
});

test('the training lesson closes a fraction of the remaining gap on each step', () => {
  assert.equal(trainingGuess(0, 6), 20);
  assert.equal(trainingGuess(50, 1), 50);
  assert.equal(trainingGuess(50, 6), 79.0625);
  for (const rate of [15, 50, 90]) {
    for (let n = 1; n <= 6; n++) {
      assert.ok(trainingGuess(rate, n) > trainingGuess(rate, n - 1));
      assert.ok(trainingGuess(rate, n) < 80);
    }
  }
});

test('the playground produces bounded, repeatable sound and keeps silence outside a cue', () => {
  for (const type of ['tone', 'pluck', 'vowel', 'hit', 'hiss']) {
    const synthesize = () => {
      const s = new Signals(1);
      if (type === 'hit') s.hit(.1);
      else if (type === 'hiss') s.hiss(.1, .6, .25);
      else s[type](.1, .6, 220);
      return s.pcm;
    };
    const pcm = synthesize();
    assert.equal(pcm.length, rate);
    assert.deepEqual(pcm, synthesize());
    assert.ok(pcm.every(v => Math.abs(v) < 1));
    assert.ok(pcm.some(v => v > .02));
    assert.ok(pcm.slice(0, rate * .1).every(v => v === 0));
    assert.ok(pcm.slice(rate * .7).every(v => v === 0));
  }
});

test('each local WebM includes its audio and all eight current lesson captions', () => {
  for (const lesson of lessons) {
    const media = readFileSync(new URL('./public/lessons/' + lesson.id + '.webm', import.meta.url));
    assert.ok(media.length < 32 * 1024 ** 2, 'file must fit the Studio static asset limit');
    for (const codec of ['V_VP9', 'A_OPUS', 'WEBVTT']) {
      assert.ok(media.includes(codec), lesson.id + ' missing ' + codec);
    }
    for (const [, first, second] of lesson.steps) {
      assert.ok(media.includes(first) && media.includes(second), 'stale captions for ' + lesson.id);
    }
  }
});

test('lesson presets, free play and caption stills are in range', () => {
  for (const lesson of lessons) {
    assert.equal(lesson.steps.length, 4);
    const values = lesson.examples.map(([, value]) => value);
    assert.equal(new Set(values).size, 3);
    for (const v of [lesson.initial, ...values]) {
      assert.ok(v >= lesson.min && v <= lesson.max, lesson.name);
    }
    assert.ok(lesson.previewTime >= 0 && lesson.previewTime < lesson.steps.length);
    for (const [cue, offset] of Object.entries(lesson.stills || {})) {
      assert.ok(Number(cue) < lesson.steps.length * 2 && offset >= 0 && offset < .5);
    }
  }
});

test('available GPU hardware never labels native or idle sessions as accelerated', () => {
  const ready = {
    onnx_available: true,
    onnx_compiled: true,
    onnx_gpu_available: true,
    onnx_providers: ['DmlExecutionProvider', 'CPUExecutionProvider'],
    gpu_device_name: 'Example adapter',
    onnx_candidate_provider: 'DML',
  };
  const native = describeDevices({ ...ready, pipeline_info: {
    provider: 'none', separator_provider: 'CPU', transcriber_provider: 'CPU',
  } });
  assert.equal(native.summary, 'CPU');
  assert.equal(native.tool, 'ONNX ready');
  assert.equal(native.separatorGpu, false);
  assert.match(native.details, /preference DirectML/);
  assert.equal(describeDevices(ready).summary, 'Idle');
  assert.equal(describeDevices({ onnx_compiled: false }).tool, 'ONNX off');
});

test('a forced CPU session overrides the advertised provider list without a failure warning', () => {
  const devices = describeDevices({
    onnx_compiled: true, onnx_cpu_forced: true, onnx_providers: ['CUDAExecutionProvider'],
    pipeline_info: { provider: 'CPU', separator_provider: 'CPU', transcriber_provider: 'CPU' },
  });
  assert.equal(devices.tool, 'ONNX CPU');
  assert.equal(devices.tone, 'is-ok');
  assert.match(devices.details, /CPU selected by OVERTONE_ONNX_DEVICE/);
  assert.doesNotMatch(devices.details, /CUDA|failed/);
});

test('a GPU transcriber does not change the device of a CPU separator', () => {
  const devices = describeDevices({ pipeline_info: {
    provider: 'CUDA', separator_provider: 'CPU', transcriber_provider: 'CUDA',
  } });
  assert.equal(devices.tool, 'ONNX CUDA');
  assert.equal(devices.separatorLabel, 'CPU');
  assert.equal(devices.separatorGpu, false);
  assert.equal(devices.summary, 'Stems CPU · Notes CUDA');
});

test('mixed sessions show which model recovered from a device failure', () => {
  const devices = describeDevices({ pipeline_info: {
    provider: 'mixed', separator_provider: 'DML', transcriber_provider: 'CPU',
    separator_fallback_from: 'none', transcriber_fallback_from: 'DML',
  } });
  assert.equal(devices.separatorGpu, true);
  assert.equal(devices.transcriberGpu, false);
  assert.equal(devices.anyGpu, true);
  assert.equal(devices.tone, 'is-warn');
  assert.equal(devices.tool, 'ONNX DirectML / CPU fallback');
  assert.equal(devices.details, 'Stems DirectML · Notes CPU (after DirectML failed)');
});

test('RTX 5080 mixed fallback reports CPU stems after DirectML failure and DirectML notes', () => {
  const devices = describeDevices({
    onnx_compiled: true,
    onnx_available: true,
    gpu_device_name: 'NVIDIA GeForce RTX 5080',
    pipeline_info: {
      provider: 'mixed',
      separator_provider: 'CPU',
      separator_fallback_from: 'DML',
      transcriber_provider: 'DML',
      transcriber_fallback_from: 'none',
    },
  });
  assert.equal(devices.tool, 'ONNX CPU / DirectML fallback');
  assert.equal(devices.tone, 'is-warn');
  assert.equal(devices.summary, 'Stems CPU · Notes DirectML');
  assert.equal(devices.separatorLabel, 'CPU');
  assert.equal(devices.separatorGpu, false);
  assert.equal(devices.transcriberGpu, true);
  assert.equal(devices.anyGpu, true);
  assert.equal(
    devices.details,
    'Stems CPU (after DirectML failed) · Notes DirectML · Detected hardware NVIDIA GeForce RTX 5080',
  );
});

test('both stages on DirectML report healthy GPU acceleration with no fallback', () => {
  const devices = describeDevices({
    onnx_compiled: true,
    onnx_available: true,
    pipeline_info: {
      provider: 'DML',
      separator_provider: 'DML',
      transcriber_provider: 'DML',
      separator_fallback_from: 'none',
      transcriber_fallback_from: 'none',
    },
  });
  assert.equal(devices.tool, 'ONNX DirectML');
  assert.equal(devices.tone, 'is-ok');
  assert.equal(devices.summary, 'DirectML');
  assert.equal(devices.separatorLabel, 'DirectML');
  assert.equal(devices.separatorGpu, true);
  assert.equal(devices.transcriberGpu, true);
  assert.equal(devices.anyGpu, true);
  assert.equal(devices.details, 'Stems DirectML · Notes DirectML');
});

test('both stages recovered to CPU after CUDA failure show warning fallback', () => {
  const devices = describeDevices({
    onnx_compiled: true,
    onnx_available: true,
    pipeline_info: {
      provider: 'CPU',
      separator_provider: 'CPU',
      transcriber_provider: 'CPU',
      separator_fallback_from: 'CUDA',
      transcriber_fallback_from: 'CUDA',
    },
  });
  assert.equal(devices.tool, 'ONNX CPU fallback');
  assert.equal(devices.tone, 'is-warn');
  assert.equal(devices.summary, 'CPU');
  assert.equal(devices.separatorGpu, false);
  assert.equal(devices.transcriberGpu, false);
  assert.equal(devices.anyGpu, false);
  assert.equal(devices.details, 'Stems CPU (after CUDA failed) · Notes CPU (after CUDA failed)');
});

test('single CPU fallback after DirectML failure warns without claiming GPU', () => {
  const devices = describeDevices({
    onnx_compiled: true,
    onnx_available: true,
    pipeline_info: {
      provider: 'CPU',
      separator_provider: 'CPU',
      separator_fallback_from: 'DML',
      transcriber_provider: 'none',
      transcriber_fallback_from: 'none',
    },
  });
  assert.equal(devices.tool, 'ONNX CPU fallback');
  assert.equal(devices.tone, 'is-warn');
  assert.equal(devices.separatorGpu, false);
  assert.equal(devices.transcriberGpu, false);
  assert.equal(devices.anyGpu, false);
  assert.equal(devices.details, 'Stems CPU (after DirectML failed) · Notes Idle');
});

test('compiled ONNX with missing models reports models missing and off tone', () => {
  const devices = describeDevices({
    onnx_compiled: true,
    onnx_available: false,
    gpu_device_name: 'NVIDIA GeForce RTX 5080',
  });
  assert.equal(devices.tool, 'ONNX models missing');
  assert.equal(devices.tone, 'is-off');
  assert.equal(devices.summary, 'Idle');
  assert.equal(devices.separatorLabel, 'Idle');
  assert.equal(devices.separatorGpu, false);
  assert.equal(devices.transcriberGpu, false);
  assert.equal(devices.anyGpu, false);
});

test('ROCM and CoreML format labels and GPU flags accurately', () => {
  const rocm = describeDevices({
    pipeline_info: {
      provider: 'ROCM',
      separator_provider: 'ROCM',
      transcriber_provider: 'ROCM',
    },
  });
  assert.equal(rocm.tool, 'ONNX ROCm');
  assert.equal(rocm.summary, 'ROCm');
  assert.equal(rocm.separatorLabel, 'ROCm');
  assert.equal(rocm.separatorGpu, true);
  assert.equal(rocm.transcriberGpu, true);
  assert.equal(rocm.anyGpu, true);
  assert.equal(rocm.tone, 'is-ok');

  const coreml = describeDevices({
    pipeline_info: {
      provider: 'mixed',
      separator_provider: 'CoreML',
      transcriber_provider: 'CPU',
    },
  });
  assert.equal(coreml.tool, 'ONNX CoreML / CPU');
  assert.equal(coreml.summary, 'Stems CoreML · Notes CPU');
  assert.equal(coreml.separatorLabel, 'CoreML');
  assert.equal(coreml.separatorGpu, true);
  assert.equal(coreml.transcriberGpu, false);
  assert.equal(coreml.anyGpu, true);
  assert.equal(coreml.tone, 'is-ok');
});

test('onnx_cpu_forced with missing models or idle session reports accurately without GPU hints', () => {
  const missing = describeDevices({
    onnx_compiled: true,
    onnx_available: false,
    onnx_cpu_forced: true,
    onnx_candidate_provider: 'DML',
    gpu_device_name: 'NVIDIA GeForce RTX 5080',
  });
  assert.equal(missing.tool, 'ONNX models missing');
  assert.equal(missing.tone, 'is-off');
  assert.equal(missing.summary, 'Idle');
  assert.equal(missing.separatorGpu, false);
  assert.equal(missing.transcriberGpu, false);
  assert.equal(missing.anyGpu, false);
  assert.match(missing.details, /CPU selected by OVERTONE_ONNX_DEVICE/);
  assert.doesNotMatch(missing.details, /RTX 5080|DirectML|failed/);

  const idle = describeDevices({
    onnx_compiled: true,
    onnx_available: true,
    onnx_cpu_forced: true,
    onnx_candidate_provider: 'CPU',
    gpu_device_name: 'NVIDIA GeForce RTX 5080',
  });
  assert.equal(idle.tool, 'ONNX ready');
  assert.equal(idle.tone, 'is-ok');
  assert.equal(idle.summary, 'Idle');
  assert.equal(idle.anyGpu, false);
  assert.match(idle.details, /CPU selected by OVERTONE_ONNX_DEVICE/);
  assert.doesNotMatch(idle.details, /RTX 5080|failed/);
});

test('built-in CPU backend names are never mislabeled as GPU', () => {
  for (const [sep, tr] of [['hpss', 'poly'], ['unet', 'cnn']]) {
    const devices = describeDevices({
      gpu_device_name: 'NVIDIA GeForce RTX 5080',
      onnx_gpu_available: true,
      pipeline_info: { provider: 'none', separator_provider: sep, transcriber_provider: tr },
    });
    assert.equal(devices.separatorGpu, false);
    assert.equal(devices.transcriberGpu, false);
    assert.equal(devices.anyGpu, false);
  }
});

test('browser WAV upload keeps opposing stereo channels and fits ten minutes', async () => {
  const left = Float32Array.of(0.75, -1);
  const right = Float32Array.of(-0.75, 1);
  const wav = new DataView(await pcm.encodeWavPcm16([[left, right]], 2, 44100).arrayBuffer());
  assert.equal(wav.getUint16(22, true), 2);
  assert.equal(wav.getUint32(28, true), 44100 * 4);
  assert.equal(wav.getUint16(32, true), 4);
  assert.equal(wav.getUint32(40, true), 8);
  assert.deepEqual([44, 46, 48, 50].map(i => wav.getInt16(i, true)), [24575, -24576, -32768, 32767]);
  assert.equal(pcm.uploadRate(180, 2), 44100);
  assert.equal(pcm.uploadRate(600, 1), 44100);
  for (const seconds of [380, 381, 500, 550, 600]) {
    assert.ok(pcm.uploadRate(seconds, 2) * seconds * 4 + pcm.HEADER_BYTES <= pcm.MAX_UPLOAD);
  }
});

function mixerFixture(withLimiter = false) {
  const sources = [];
  const gains = [];
  const limiters = [];
  const ctx = {
    currentTime: 10,
    ...(withLimiter ? {
      createDynamicsCompressor() {
        const node = {
          threshold: { value: 0 }, knee: { value: 0 }, ratio: { value: 1 },
          attack: { value: 0 }, release: { value: 0 },
          connect(dest) { this.dest = dest; }, disconnect() { this.disconnected = true; },
        };
        limiters.push(node);
        return node;
      },
    } : {}),
    destination: { id: 'dest' },
    createGain() {
      const gain = { value: 0, ramps: [],
        setValueAtTime(v, t) { this.value = v; this.ramps.push(['set', v, t]); },
        cancelScheduledValues() {},
        linearRampToValueAtTime(value, end) {
          this.value = value; this.end = end; this.ramps.push(['ramp', value, end]);
        } };
      gains.push(gain);
      return { gain, connect(dest) { this.dest = dest; }, disconnect() { this.disconnected = true; } };
    },
    createBuffer(channels, frames, rate) {
      const pcm = Array.from({ length: channels }, () => new Float32Array(frames));
      return { duration: frames / rate, getChannelData: ch => pcm[ch] };
    },
    createBufferSource() {
      const source = {
        playbackRate: {},
        connect(dest) { this.dest = dest; },
        disconnect() { this.disconnected = true; },
        start(when, skip) { this.when = when; this.skip = skip; },
        stop() { this.stopped = true; },
      };
      sources.push(source);
      return source;
    },
    close() {},
  };
  const audio = { currentTime: 2, duration: 21, playbackRate: 1.25, paused: false, readyState: 4 };
  const errors = [];
  const mixer = new StemMixer(ctx, audio, 7, () => {}, () => errors.push('failed'));
  return { ctx, audio, errors, gains, limiters, mixer, sources };
}

test('mixer streams only audible ranges with a shared clock, exact mute and seek cancellation', async t => {
  const { ctx, audio, errors, gains, limiters, mixer, sources } = mixerFixture(true);
  const frames = 8000 * audio.duration;
  const left = new Float32Array(frames).fill(0.5);
  const right = new Float32Array(frames).fill(-0.5);
  const file = await pcm.encodeWavPcm16([[left, right]], frames, 8000).arrayBuffer();
  const requests = [];
  t.mock.method(globalThis, 'fetch', async (url, opts) => {
    const stem = new URL(url, 'http://localhost').searchParams.get('stem');
    const [a, reqEnd] = opts.headers.Range.slice(6).split('-').map(Number);
    const b = Math.min(reqEnd, file.byteLength - 1);
    requests.push({ stem, start: a, end: b, signal: opts.signal });
    return new Response(file.slice(a, b + 1), { status: 206, headers: {
      'content-range': 'bytes ' + a + '-' + b + '/' + file.byteLength,
      etag: '"7-' + stem + '"',
    } });
  });
  mixer.setVolume('vocals', 0);
  mixer.setVolume('bass', 0.8);
  mixer.setVolume('drums', 1);
  mixer.sync();
  ctx.currentTime += 0.2;
  audio.currentTime += 0.25;
  await new Promise(setImmediate);
  assert.equal(requests.length, 4); // Single round-trip header+PCM, two windows per part.
  assert.equal(requests[0].start, 0);
  assert.equal(requests[1].start, 0);
  assert.ok(requests.every(r => r.stem !== 'vocals'));
  assert.equal(limiters.length, 1);
  assert.equal(limiters[0].threshold.value, -0.5);
  assert.equal(limiters[0].ratio.value, 20);
  assert.equal(limiters[0].knee.value, 0);
  assert.equal(limiters[0].attack.value, 0.002);
  assert.equal(sources.length, 4);
  assert.equal(sources[0].when, sources[1].when);
  assert.equal(sources[0].skip, sources[1].skip);
  assert.ok(Math.abs(sources[0].skip - (2 + (sources[0].when - 10) * 1.25)) < 1e-8);
  assert.equal(sources[2].when, 10 + (8 - 2) / 1.25);
  assert.equal(sources[2].skip, 0);
  // Per-source click-free fade-in applies only when skip > 0.
  assert.ok(gains.length >= 6);
  assert.equal(gains[0].value, 1); // masterGain sits between stem gains and limiter
  assert.deepEqual(gains[4].ramps[0], ['set', 0, sources[0].when]);
  assert.equal(gains[4].ramps[1][0], 'ramp');
  assert.equal(gains[4].ramps[1][1], 1);
  assert.ok(Math.abs(gains[4].ramps[1][2] - (sources[0].when + 0.01)) < 1e-9);
  assert.equal(sources[0].buffer.getChannelData(1)[0], -0.5);
  mixer.setVolume('bass', 0);
  assert.equal(gains[2].value, 0);
  assert.equal(gains[2].end, ctx.currentTime + 0.01);
  audio.currentTime = 19;
  mixer.sync();
  assert.ok(sources.every(s => s.stopped));
  mixer.stop();
  assert.ok(requests.at(-1).signal.aborted);
  await new Promise(setImmediate);
  assert.equal(sources.length, 4);
  mixer.sync();
  await new Promise(setImmediate);
  assert.equal(sources.length, 5);
  assert.equal(sources[4].buffer.duration, 5);
  const count = requests.length;
  mixer.stop();
  audio.currentTime = 17;
  audio.playbackRate = 0.75;
  mixer.sync();
  assert.equal(requests.length, count);
  assert.equal(sources[5].buffer, sources[4].buffer);
  assert.equal(sources[5].playbackRate.value, 0.75);
  assert.deepEqual(errors, []);
  mixer.close();
});

test('decodePcm16 fast Int16Array path matches DataView fallback bit-for-bit', () => {
  const channels = 2;
  const frames = 17;
  const raw = new ArrayBuffer(1 + frames * channels * 2);
  const view = new DataView(raw, 1);
  for (let i = 0; i < frames * channels; ++i) {
    view.setInt16(i * 2, (i * 1973 - 32768) % 65536 - 32768, true);
  }
  const aligned = new ArrayBuffer(frames * channels * 2);
  new Uint8Array(aligned).set(new Uint8Array(raw, 1));
  const makeBuf = () => {
    const ch = Array.from({ length: channels }, () => new Float32Array(frames));
    return { getChannelData: i => ch[i], ch };
  };
  const fastBuf = makeBuf();
  const slowBuf = makeBuf();
  decodePcm16(aligned, 0, channels, frames, fastBuf, false);
  decodePcm16(raw, 1, channels, frames, slowBuf, true);
  assert.deepEqual(fastBuf.ch[0], slowBuf.ch[0]);
  assert.deepEqual(fastBuf.ch[1], slowBuf.ch[1]);
});

test('mixer drift tolerance uses 40 ms hysteresis without stuttering on one slow tick', async t => {
  const { ctx, audio, mixer, sources } = mixerFixture();
  const frames = 8000 * audio.duration;
  const mono = new Float32Array(frames).fill(0.25);
  const file = await pcm.encodeWavPcm16([[mono]], frames, 8000).arrayBuffer();
  t.mock.method(globalThis, 'fetch', async (url, opts) => {
    const stem = new URL(url, 'http://localhost').searchParams.get('stem');
    const [a, reqEnd] = opts.headers.Range.slice(6).split('-').map(Number);
    const b = Math.min(reqEnd, file.byteLength - 1);
    return new Response(file.slice(a, b + 1), { status: 206, headers: {
      'content-range': 'bytes ' + a + '-' + b + '/' + file.byteLength,
      etag: '"7-' + stem + '"',
    } });
  });
  audio.playbackRate = 1;
  mixer.setVolume('bass', 1);
  mixer.sync();
  await new Promise(setImmediate);
  assert.ok(sources.length >= 1);
  const first = sources[0];
  // Single 60 ms drift strike must NOT stop playback.
  ctx.currentTime += 0.06;
  mixer.sync();
  assert.ok(!first.stopped);
  // Second consecutive 60 ms drift strike MUST resync (stop + restart).
  mixer.sync();
  assert.ok(first.stopped);
  mixer.close();
});

test('mixer rejects stale song ranges before playing them', async t => {
  const { errors, mixer, sources } = mixerFixture();
  t.mock.method(globalThis, 'fetch', async () => new Response(new Uint8Array(44), {
    status: 206, headers: { etag: '"6-vocals"', 'content-range': 'bytes 0-43/44' },
  }));
  mixer.setVolume('vocals', 1);
  mixer.sync();
  await new Promise(setImmediate);
  assert.equal(errors.length, 1);
  assert.equal(sources.length, 0);
  mixer.close();
});

test('mixer masterGain scales output cleanly while preserving stem fader ratios and global sync', () => {
  const createdNodes = [];
  const makeCtx = () => {
    const gains = [];
    const limiters = [];
    const ctx = {
      currentTime: 5,
      destination: { id: 'dest' },
      createDynamicsCompressor() {
        const node = {
          threshold: { value: 0 }, knee: { value: 0 }, ratio: { value: 1 },
          attack: { value: 0 }, release: { value: 0 },
          connect(dest) { this.dest = dest; }, disconnect() { this.disconnected = true; },
        };
        limiters.push(node);
        return node;
      },
      createGain() {
        const gain = { value: 0, ramps: [],
          setValueAtTime(v, t) { this.value = v; this.ramps.push(['set', v, t]); },
          cancelScheduledValues() {},
          linearRampToValueAtTime(v, t) { this.value = v; this.end = t; this.ramps.push(['ramp', v, t]); } };
        const node = { gain, connect(dest) { this.dest = dest; }, disconnect() { this.disconnected = true; } };
        gains.push(node);
        return node;
      },
      close() {},
    };
    createdNodes.push({ ctx, gains, limiters });
    return ctx;
  };
  const audio = { currentTime: 0, duration: 20, playbackRate: 1, paused: true, readyState: 4 };
  try {
    StemMixer.setGlobalMasterVolume(0.8);
    const mixer = new StemMixer(makeCtx(), audio, 1, () => {}, () => {});
    const { ctx, gains, limiters } = createdNodes[0];
    const masterNode = gains[0];
    assert.equal(masterNode.gain.value, 0.8);
    assert.equal(masterNode.dest, limiters[0]);
    assert.equal(limiters[0].dest, ctx.destination);

    // Stem gains route into masterGain, preserving relative fader ratios.
    mixer.setVolume('vocals', 0.5);
    mixer.setVolume('bass', 1.0);
    assert.equal(gains[1].dest, masterNode);
    assert.equal(gains[2].dest, masterNode);
    assert.equal(gains[1].gain.value, 0.5);
    assert.equal(gains[2].gain.value, 1.0);

    // Clamps out-of-range inputs and ramps smoothly to exact digital 0.
    mixer.setMasterVolume(1.7);
    assert.equal(masterNode.gain.value, 1);
    assert.deepEqual(masterNode.gain.ramps.at(-2), ['set', 0.8, 5]);
    assert.equal(masterNode.gain.ramps.at(-1)[1], 1);
    assert.ok(Math.abs(masterNode.gain.ramps.at(-1)[2] - 5.01) < 1e-9);

    ctx.currentTime = 6;
    mixer.setMasterVolume(-0.4);
    assert.equal(masterNode.gain.value, 0);
    assert.deepEqual(masterNode.gain.ramps.at(-2), ['set', 1, 6]);
    assert.equal(masterNode.gain.ramps.at(-1)[1], 0);
    assert.ok(Math.abs(masterNode.gain.ramps.at(-1)[2] - 6.01) < 1e-9);
    // Relative stem ratios are untouched by master mute.
    assert.equal(gains[1].gain.value, 0.5);
    assert.equal(gains[2].gain.value, 1.0);

    // Global master volume updates existing mixers and initializes new ones (e.g. karaoke).
    StemMixer.setGlobalMasterVolume(0.35);
    assert.equal(masterNode.gain.value, 0.35);
    const second = new StemMixer(makeCtx(), audio, 1, () => {}, () => {});
    assert.equal(createdNodes[1].gains[0].gain.value, 0.35);
    second.setVolume('drums', 0.7);
    assert.equal(createdNodes[1].gains[1].dest, createdNodes[1].gains[0]);
    assert.equal(createdNodes[1].gains[1].gain.value, 0.7);

    mixer.close();
    assert.equal(masterNode.disconnected, true);
    second.close();
  } finally {
    StemMixer.setGlobalMasterVolume(1);
  }
});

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

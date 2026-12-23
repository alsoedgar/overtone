// The loopback server's EncodeWavPcm16 emits a fixed, uncompressed WAVE
// header. Never apply its byte offsets to arbitrary imported audio.
export const HEADER_BYTES = 44;
export const MAX_UPLOAD = 64 * 1024 * 1024;

export function encodeWavPcm16(chunks: Float32Array[][], frames: number, sr: number): Blob {
  const channels = chunks[0].length;
  const stride = channels * 2;
  const buf = new ArrayBuffer(HEADER_BYTES + frames * stride);
  const view = new DataView(buf);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + frames * stride, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sr, true);
  view.setUint32(28, sr * stride, true);
  view.setUint16(32, stride, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, frames * stride, true);
  let offset = HEADER_BYTES;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk[0].length; ++i) {
      for (let ch = 0; ch < channels; ++ch) {
        const sample = Math.max(-1, Math.min(1, chunk[ch][i]));
        view.setInt16(offset, sample < 0 ? sample * 32768 : sample * 32767, true);
        offset += 2;
      }
    }
  }
  return new Blob([buf], { type: 'audio/wav' });
}

// Preserve the left/right cues used to separate centered vocals. Only
// resample when a long decoded recording would exceed the upload limit.
export function uploadRate(seconds: number, channels: number): number {
  return [44100, 32000, 24000].find(rate =>
    Math.ceil(seconds * rate) * channels * 2 + HEADER_BYTES <= MAX_UPLOAD) ?? 24000;
}

export async function decodeLocalFile(blob: Blob): Promise<Blob> {
  const context = new OfflineAudioContext(2, 1, 44100);
  let audio: AudioBuffer;
  try {
    audio = await context.decodeAudioData(await blob.arrayBuffer());
  } catch {
    throw new Error('The browser could not decode this file. Try WAV or install ffmpeg.');
  }
  if (audio.duration > 600) throw new Error('Choose a recording of up to ten minutes.');
  const channels = Math.min(2, audio.numberOfChannels);
  const rate = uploadRate(audio.duration, channels);
  if (rate !== audio.sampleRate || channels !== audio.numberOfChannels) {
    const render = new OfflineAudioContext(channels, Math.ceil(audio.duration * rate), rate);
    const source = render.createBufferSource();
    source.buffer = audio;
    source.connect(render.destination);
    source.start();
    audio = await render.startRendering();
  }
  const pcm = Array.from({ length: channels }, (_, ch) => audio.getChannelData(ch));
  return encodeWavPcm16([pcm], audio.length, audio.sampleRate);
}

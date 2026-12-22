# Transcription Module (`ovt_transcription`)

Implements Stage 3 of the `overtone` pipeline: converting audio buffers into
timestamped `overtone::core::NoteEvent` lists and exporting Standard MIDI Files
(SMF Format 0).

## Components

- **Onset detection (`onset_detector.h`)**: Half-wave rectified, log-compressed
  spectral flux normalized to peak novelty, adaptive moving-median threshold,
  local peak picking, and refractory suppression.
- **YIN monophonic tracker (`yin_tracker.h`)**: Implements de Cheveigné &
  Kawahara (2002) using FFT-accelerated difference computation, cumulative mean
  normalized difference (CMNDF), absolute-threshold valley search, and
  parabolic lag interpolation. `YinTranscriber` implements
  `overtone::core::Transcriber`, merging stable voiced frames with onset-aware
  segmentation and optional microtonal `pitch_bends`.
- **Polyphonic salience transcriber (`polyphonic_transcriber.h`)**:
  `PolyphonicTranscriber` resamples to `22050 Hz` mono, computes a
  high-resolution STFT (`fft_size = 4096`), iteratively picks the highest
  fundamental-gated harmonic-summation salience pitch, peels its Hann main-lobe
  harmonic template from the residual spectrum, applies 3-frame majority
  smoothing, and optionally retriggers repeated notes on detected onsets.
- **Basic Pitch decoder & optional ONNX backend (`basic_pitch_decoder.h`)**:
  Pure C++20 post-processor `DecodeBasicPitchOutputs` parses row-major
  `note [T, 88]`, `onset [T, 88]`, and `contour [T, 264]` posterior tensors
  into `NoteEvent`s with onset peak picking, region growing, and contour-based
  pitch-bend extraction (`3` bins/semitone, `±33.3` cents step).
  `OnnxBasicPitchTranscriber` wraps the decoder behind
  `OVERTONE_USE_ONNXRUNTIME`.
- **SMF Format 0 MIDI writer (`midi_writer.h`)**: Pure C++20 binary writer
  emitting `MThd`, `MTrk`, big-endian chunk headers, variable-length delta
  times, tempo meta-event (`FF 51 03`), optional RPN 0,0 pitch-bend range,
  Program Change, Note On/Off, Pitch Bend (`0xE0`), and end-of-track
  (`FF 2F 00`).

## Optional Basic Pitch ONNX Export

To run pretrained Basic Pitch weights via `OnnxBasicPitchTranscriber`:

1. Export the TensorFlow/Keras Basic Pitch model to ONNX (`opset >= 13`) using
   `tf2onnx`:

   ```bash
   python -m tf2onnx.convert \
     --saved-model /path/to/basic_pitch_nmp_saved_model \
     --output basic_pitch.onnx \
     --opset 13
   ```

   Expected signature: input tensor `[1, num_samples, 1]` float32 at `22050 Hz`
   mono, and output tensors `note [1, T, 88]`, `onset [1, T, 88]`, and
   `contour [1, T, 264]`.

2. Configure CMake with ONNX Runtime enabled:

   ```bash
   cmake -B build \
     -DOVERTONE_USE_ONNXRUNTIME=ON \
     -DONNXRUNTIME_ROOT=/path/to/onnxruntime
   cmake --build build
   ```

3. Verify `OnnxBasicPitchTranscriber::IsAvailable()` returns `true` at runtime
   before calling `Transcribe()`.

# Overtone Architecture & Shared Contracts

## Module Boundaries (Conflict-Free Layout)

```text
overtone/
├── CMakeLists.txt              # Auto-discovers modules/<stage>/CMakeLists.txt
├── core/                       # Shared C++20 DSP, WAV/audio I/O, streaming ring buffer, types, synth
│   ├── include/overtone/core/  # types.h, wav.h, audio_io.h, audio_stream.h, dsp.h, process.h, synth.h
│   ├── include/overtone/test/  # check.h
│   ├── src/
│   └── tests/
├── modules/
│   ├── spectral/               # target: ovt_spectral (CQT, harmonic CQT, IF/tuning refinement)
│   ├── ml/                     # target: ovt_ml (Tensor, layers, losses, AdamW, OVTMLW01 I/O)
│   ├── recognition/            # target: ovt_recognition (fingerprinting, OVTFPDB1 v1/v2 DB)
│   ├── separation/             # target: ovt_separation (HPSS + diagnostics, cached ONNX Demucs)
│   ├── unet_separator/         # target: ovt_unet_separator + train_unet + models/unet_synth.ovtmlw
│   ├── transcription/          # target: ovt_transcription (onsets, YIN, poly, cached ONNX Basic Pitch, MIDI)
│   ├── cnn_transcriber/        # target: ovt_cnn_transcriber + train_cqt_cnn + models/cqt_cnn_synth.ovtmlw
│   ├── notation/               # target: ovt_notation (beats, chroma/key, chords, quantizer, tab, MusicXML 4.0)
│   ├── analysis/               # target: ovt_analysis (AnalysisSnapshot, JSON writer, LiveAnalyzer)
│   ├── terminal_viz/           # target: ovt_terminal_viz (optional ANSI/UTF-8 & plain live CLI view)
│   ├── audio_capture/          # target: ovt_audio_capture (optional miniaudio mic + WASAPI loopback)
│   └── web_ui/                 # target: ovt_web_ui (optional loopback HTTP/SSE server, url_guard, ws2_32 on WIN32)
├── cli/                        # target: overtone + test_pipeline
├── web/                        # Vite 6 + TypeScript + VexFlow 5 studio UI (built to web/dist/)
├── ml/
│   ├── training/               # PyTorch -> ONNX scripts, GuitarSet helper, pretrained ONNX fetcher
│   └── benchmarks/             # Real-world SDR/SI-SDR, F1, BPM, key, and RTF harness (eval_overtone.py)
└── docs/
    ├── PLAN.md
    ├── ARCHITECTURE.md
    └── research/
```

## Shared Domain Types (`overtone::core`)

- `AudioBuffer`: interleaved float32 PCM (`sample_rate`, `channels`, `samples`),
  helpers `num_frames()`, `duration_sec()`, `empty()`, `at(frame, ch)`,
  `ToMono()`, `Channel()`, `Slice()`, `Normalize()`, `PeakAbs()`, `Rms()`.
- `Spectrogram`: row-major `[frame * num_bins + bin]` complex STFT matrix
  (`num_bins = fft_size / 2 + 1`), helpers `at()`, `Mag()`, `Power()`,
  `BinToHz()`, `FrameToSec()`.
- `StemSet`: `{ vocals, bass, drums, other }`.
- `NoteEvent`: `{ start_sec, end_sec, midi_pitch, velocity, confidence,
  instrument, pitch_bends }`.
- `BeatGrid`: `{ bpm, time_signature, beats_sec, downbeats_sec }`.
- `KeySignature`: `{ tonic_pitch_class (0=C..11=B), is_minor, fifths (-7..+7),
  correlation, Name() }`.
- `TabNote`: `{ string_number (1=highest pitch .. N=lowest pitch), fret,
  midi_pitch, tick, duration_ticks, velocity }`.
- `Separator`, `Transcriber`, `AudioDecoder`, `AudioFrameSource`: pluggable
  abstract interfaces.
- `AudioRingBuffer`: lock-free single-producer/single-consumer ring buffer fed
  by `overtone::audio_capture::CaptureDevice` (`miniaudio` / WASAPI loopback)
  and drained by live CLI analysis.
- `FftPlan`: cached bit-reversal + float SoA twiddle tables with `Execute`,
  `ExecuteReal`, and `ExecuteInverseReal`.

## Key Subsystems (v0.4 / v0.5)

- **Cached ONNX Inference Backends**: Both `OnnxDemucsSeparator`
  (`ovt_separation`) and `OnnxBasicPitchTranscriber` (`ovt_transcription`) are
  movable, non-copyable classes storing `Ort::Env`, `Ort::Session`, and resolved
  I/O tensor names (plus `note_idx`, `onset_idx`, `contour_idx` for Basic Pitch)
  inside a lazily initialized pimpl `struct Impl` guarded by `impl_mutex_`.
  Default zero-dep builds compile clean stubs where `IsAvailable()` returns
  `false` and inference throws an explicit rebuild message.
- **CLI Backend & Capture Wiring (`cli/src/main.cpp`)**:
  - `separate`, `transcribe`, `score`, and `pipeline` dispatch
    `--backend onnx` / `--sep onnx` / `--transcribe onnx` through
    `MakeSeparator` / `MakeTranscriber`.
  - `live` and `serve` validate `--sep onnx` / `--transcribe onnx` before
    constructing `LiveAnalyzer` (which still requires `"onnx"` dispatch in
    `modules/analysis/src/live_analyzer.cpp`).
  - `live --input mic|loopback [--device N]` links `ovt_audio_capture` when
    `OVT_USE_MINIAUDIO` is enabled, drains `AudioRingBuffer` into a 2–4 s
    rolling buffer (default 2.5 s), renders frames at `--fps`, and stops cleanly
    on `SIGINT`, `SIGTERM`, or `--max-frames`.
- **Studio Web UI (`modules/web_ui/` + `web/`)**:
  - `ovt_web_ui` exposes loopback-only HTTP/SSE endpoints with host/CSRF/CSP checks
    (including `font-src 'self' data:` for bundled VexFlow fonts), byte-range
    audio streaming, multipart upload, re-analysis, note editing, and compliant
    multi-provider URL import (`url_guard`: YouTube, SoundCloud, Bandcamp, and
    Vimeo via `yt-dlp`, guarded direct audio URLs, and Spotify links).
  - Spotify uses a canonical player URL and optional public oEmbed title.
    `POST /api/tracks/spotify` stores or removes a reference for the active
    session track. Only the official embed path is allowed as a frame.
  - `GET /api/waveform` returns the mix peak envelope for seeking.
    `POST /api/captions` pins a track revision, pipes the chosen local mix or
    vocal WAV to `ml/caption_audio.py` and returns a timed Whisper draft.
    The frontend checks for intervening edits and persists accepted cues via
    `POST /api/lyrics`. The server rejects stale revisions.
  - `web/` builds a Vite 6 + TypeScript + **VexFlow 5** frontend into
    `web/dist/` (auto-detected by `overtone serve` via
    `WebServerConfig::web_dist_dir`), while `ovt_web_ui` retains embedded
    fallback assets. The compact build shares the studio and timing code
    with the standard build and substitutes SVG for VexFlow engraving.
- **Offline ML & Benchmarks (`ml/`)**: `ml/training/` holds PyTorch scripts
  (`train_separator_onnx.py`, `train_transcriber_onnx.py`), GuitarSet
  preparation (`prepare_guitarset.py`), and pretrained ONNX downloaders
  (`fetch_pretrained_onnx.py`: Apache-2.0 Basic Pitch `nmp.onnx` and MIT
  HTDemucs 4s/6s fp16-weights). `ml/benchmarks/eval_overtone.py` computes
  SDR/SI-SDR, frame/onset F1, BPM/key accuracy, and RTF.

## CMake Build Options

- `OVERTONE_BUILD_TESTS` (default `ON`): Builds unit and integration test
  targets registered with `ctest`.
- `OVERTONE_BUILD_WEB` (default `ON`): Builds `ovt_web_ui` (zero external
  libraries; links `ws2_32` on Windows) and enables `overtone serve`.
- `OVERTONE_USE_MINIAUDIO` (default `OFF`): Builds `ovt_audio_capture` using
  `third_party/miniaudio` (mic and Windows WASAPI loopback), links it into
  `overtone`, and defines `OVT_USE_MINIAUDIO=1`.
- `OVERTONE_USE_ONNXRUNTIME` (default `OFF`): Enables optional ONNX Runtime
  hooks in `separation` (HTDemucs) and `transcription` (Basic Pitch) when
  `ONNXRUNTIME_ROOT` is provided.
- Default build requires zero external libraries beyond a C++20 compiler and
  CMake.

## Coding Conventions (Google C++ Style Guide)

- Headers use `.h` with `#ifndef OVT_<MODULE>_<FILE>_H_` include guards and
  2-space indentation.
- Types (`class`, `struct`, `enum class`) and functions use `PascalCase`; cheap
  inline accessors and local variables use `snake_case`; constants and
  enumerators use `kPascalCase`; private data members end with `_`.
- Namespaces: `overtone::core`, `overtone::spectral`, `overtone::ml`,
  `overtone::recognition`, `overtone::separation`, `overtone::unet_separator`,
  `overtone::transcription`, `overtone::cnn_transcriber`, `overtone::notation`,
  `overtone::analysis`, `overtone::terminal_viz`, `overtone::audio_capture`,
  `overtone::web_ui`.
- Compiler flags: `-Wall -Wextra -Wpedantic` (GNU/Clang) and
  `/W4 /permissive-` (MSVC) with strict ISO C++20 (`CMAKE_CXX_EXTENSIONS OFF`).
- Comments explain non-obvious invariants, formulas, or contracts rather than
  restating code.
- Every module exposes public headers under
  `modules/<stage>/include/overtone/<stage>/` and registers a `ctest` target
  using `overtone/test/check.h`.

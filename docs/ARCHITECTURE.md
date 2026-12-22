# Overtone Architecture & Shared Contracts

## Module Boundaries (Conflict-Free Layout)

```text
overtone/
├── CMakeLists.txt              # Auto-discovers modules/<stage>/CMakeLists.txt
├── core/                       # Shared C++20 DSP, WAV, types, interfaces, synth, test macros
│   ├── include/overtone/core/       # Public headers (types.h, wav.h, dsp.h, synth.h)
│   ├── include/overtone/test/       # Header-only test harness (check.h)
│   ├── src/
│   └── tests/
├── modules/
│   ├── recognition/            # Branch: feat/stage1-recognition (target: ovt_recognition)
│   ├── separation/             # Branch: feat/stage2-separation  (target: ovt_separation)
│   ├── transcription/          # Branch: feat/stage3-transcription (target: ovt_transcription)
│   └── notation/               # Branch: feat/stage4-sheet-tabs  (target: ovt_notation)
├── cli/                        # Branch: feat/cli-integration    (target: overtone)
└── docs/
    ├── PLAN.md
    ├── ARCHITECTURE.md
    └── research/
```

## Shared Domain Types (`overtone::core`)

- `AudioBuffer`: interleaved float32 PCM (`sample_rate`, `channels`, `samples`), helpers `num_frames()`, `duration_sec()`, `at(frame, ch)`, `ToMono()`, `Normalize()`, `Slice()`.
- `Spectrogram`: row-major `[frame * num_bins + bin]` complex STFT matrix (`num_bins = fft_size / 2 + 1`), helpers `Mag()`, `Power()`, `BinToHz()`, `FrameToSec()`.
- `StemSet`: `{ vocals, bass, drums, other }` (`AudioBuffer` each, matching input sample rate & frame count).
- `NoteEvent`: `{ start_sec, end_sec, midi_pitch, velocity, confidence, instrument, pitch_bends }`.
- `BeatGrid`: `{ bpm, time_signature, beats_sec, downbeats_sec }`.
- `KeySignature`: `{ tonic_pitch_class (0=C..11=B), is_minor, fifths (-7..+7), correlation, Name() }`.
- `TabNote`: `{ string_number (1=highest pitch .. N=lowest pitch, MusicXML 4.0 convention), fret, midi_pitch, tick, duration_ticks, velocity }`.
- `Separator`: `StemSet Separate(const AudioBuffer& mix) const`.
- `Transcriber`: `std::vector<NoteEvent> Transcribe(const AudioBuffer& audio, const std::string& instrument) const`.

## CMake Build Option

- `OVERTONE_USE_ONNXRUNTIME` (default `OFF`): Enables optional ONNX Runtime execution provider hooks in `separation` (HTDemucs) and `transcription` (Basic Pitch) when `ONNXRUNTIME_ROOT` is provided.
- Default build requires zero external libraries beyond a C++20 compiler and CMake.

## Coding Conventions (Google C++ Style Guide)

- Headers use `.h` with `#ifndef OVT_<MODULE>_<FILE>_H_` include guards and 2-space indentation.
- Types (`class`, `struct`, `enum class`) and functions use `PascalCase`; cheap inline accessors and local variables use `snake_case`; constants and enumerators use `kPascalCase`; private data members end with `_`.
- Namespaces: `overtone::core`, `overtone::recognition`, `overtone::separation`, `overtone::transcription`, `overtone::notation`.
- Compiler flags: `-Wall -Wextra -Wpedantic`.
- Comments explain non-obvious invariants, formulas, or design constraints rather than restating code.
- Every module exposes public headers under `modules/<stage>/include/overtone/<stage>/`, links `ovt_core`, and registers a `ctest` target using `overtone/test/check.h`.

# MusicNoteAI (C++20 Ground-Up Audio Intelligence & Notation Engine)

A modular, dependency-free **C++20** audio analysis, recognition, separation, transcription, and sheet-music/tablature engine built from first principles—with clean plugin interfaces where pretrained ML models (HTDemucs / Basic Pitch via ONNX Runtime) make sense pragmatically.

## Four-Stage Architecture

| Stage | Module | Ground-Up Feasibility | What Is Built Here |
| --- | --- | --- | --- |
| 1. Audio Recognition (Shazam-style) | `modules/recognition` | **Very High** | 100% from scratch: anti-aliased resampling, STFT spectrogram, 2D local-maxima constellation peak picking, target-zone combinatorial hashing (32-bit packed hash), binary index persistence, and time-offset histogram matching. |
| 2. Instrument Separation (Stems) | `modules/separation` | **Low–Medium** | 100% from scratch DSP baseline: Fitzgerald (2010) HPSS with horizontal/vertical median filtering + Wiener soft masks + harmonic-band stem routing (`vocals`, `bass`, `drums`, `other`), plus `ISeparator` and optional ONNX Runtime HTDemucs backend scaffold & export guide. |
| 3. Audio-to-MIDI (Transcription) | `modules/transcription` | **Medium** | 100% from scratch transcriber: spectral-flux onset detection, YIN monophonic pitch tracker (CMNDF + parabolic interpolation), iterative harmonic-salience polyphonic transcriber, Basic Pitch 3-head (`note`/`onset`/`contour`) C++ post-processor, and Standard MIDI File (SMF) writer. Optional ONNX Runtime Basic Pitch backend scaffold. |
| 4. Sheet Music & Tabs | `modules/notation` | **High** | 100% from scratch: Ellis (2007) dynamic programming beat tracker, Krumhansl-Schmuckler 24-key estimator, dynamic rhythmic quantization with barline splitting, Viterbi DP fretboard optimizer (guitar/bass/ukulele), MusicXML 4.0 exporter (dual standard + TAB staff), and ASCII tab renderer. |

## Git Branch Strategy

- `main`: Repository documentation, architecture contract, and research notes.
- `dev/musicnoteai`: Integration development branch containing all merged modules and the unified CLI.
- `feat/core-dsp`: Shared zero-dependency C++20 core library (`AudioBuffer`, WAV I/O, Cooley-Tukey FFT, STFT/ISTFT with COLA overlap-add, pitch utilities, test harness).
- `feat/stage1-recognition`: Stage 1 Shazam-style audio fingerprinting & recognition.
- `feat/stage2-separation`: Stage 2 stem separation (HPSS/Wiener baseline + ONNX HTDemucs interface).
- `feat/stage3-transcription`: Stage 3 audio-to-MIDI transcription (onset + YIN + polyphonic salience + MIDI writer + Basic Pitch decoder).
- `feat/stage4-sheet-tabs`: Stage 4 beat tracking, key estimation, quantization, Viterbi tabs, MusicXML 4.0 & ASCII tab export.
- `feat/cli-integration`: Unified `musicnoteai` CLI and full end-to-end verification pipeline.

## Build & Test (MSYS2 MinGW-w64 / CMake)

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Documentation

- [docs/PLAN.md](docs/PLAN.md) — Roadmap, milestones, and pragmatic ML vs. ground-up trade-offs.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Shared data contracts, module boundaries, and branch integration protocol.
- [docs/research/README.md](docs/research/README.md) — Grounded algorithm notes and exact parameters from primary literature.

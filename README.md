# Overtone

A modular, zero-dependency **C++20** audio analysis, recognition, separation, transcription, and sheet-music/tablature engine built from first principles—including ground-up FFT/CQT transforms, pure C++20 backpropagation/Adam training, trained compact neural checkpoints, and optional ONNX Runtime hooks for larger pretrained models.

## Module Overview

| Module | Library Target | What Is Built |
| --- | --- | --- |
| `core/` | `ovt_core` | PCM8/16/24/32 & float32 WAV I/O, windowed-sinc anti-aliased resampling, iterative radix-2 Cooley-Tukey FFT/IFFT, COLA-normalized STFT/ISTFT, spectral flux, pitch utilities, additive synth, test harness. |
| `modules/spectral/` | `ovt_spectral` | Octave-decimated Constant-Q Transform (CQT) with sparse spectral kernels, harmonic CQT, log-parabolic peak interpolation, and phase-vocoder instantaneous frequency refinement. |
| `modules/ml/` | `ovt_ml` | Contiguous NCHW `Tensor`, `Linear`, `Conv2d`, `MaxPool2d2x2`, `Upsample2dNearest`, skip-channel concat, activations, MSE/L1/BCE losses, AdamW optimizer with clipping, and `OVTMLW01` checkpoint I/O (finite-difference gradient-checked). |
| `modules/recognition/` | `ovt_recognition` | Avery Wang (2003) constellation peak picking, 32-bit target-zone combinatorial hashing, 64-bit posting index, FNV-1a binary persistence (`OVTFPDB1`), and time-offset histogram matching. |
| `modules/separation/` | `ovt_separation` | FitzGerald (2010) median-filter HPSS with Wiener soft masks, stereo mid/side vocal weighting, partition-of-unity 4-stem routing, plus optional ONNX Runtime HTDemucs interface (`-DOVERTONE_USE_ONNXRUNTIME=ON`). |
| `modules/unet_separator/` | `ovt_unet_separator` | Compact 7,220-parameter pure C++20 2D spectral U-Net (`28.6 KB` checkpoint `models/unet_synth.ovtmlw`) trained from scratch on synthetic multitrack mixtures (mean held-out SDR `0.46 -> 7.59 dB`, `+7.13 dB`; 64-band Oracle IRM ceiling `10.67 dB`). |
| `modules/transcription/` | `ovt_transcription` | Spectral-flux onset detector, FFT-accelerated YIN pitch tracker (`< 5 cents`), iterative harmonic-salience polyphonic transcriber with spectral peeling, Basic Pitch 3-head C++ decoder, optional ONNX Runtime interface, and SMF Format 0 MIDI writer. |
| `modules/cnn_transcriber/` | `ovt_cnn_transcriber` | Compact 13,390-parameter pure C++20 3-channel CQT pitch & onset CNN (`52.7 KB` checkpoint `models/cqt_cnn_synth.ovtmlw`) trained from scratch on synthetic mono/polyphonic audio (held-out frame F1 `0.940`, decoded note-onset F1 `0.923`). |
| `modules/notation/` | `ovt_notation` | Ellis (2007) DP beat tracker, Krumhansl-Schmuckler 24-key estimator, dynamic rhythmic quantizer with barline tie splitting, Viterbi DP fretboard optimizer (guitar/drop-D/bass/ukulele), MusicXML 4.0 exporter, and wrapped ASCII tab renderer. |
| `cli/` | `overtone` | Unified CLI (`index`, `recognize`, `separate`, `transcribe`, `score`, `pipeline`, `demo`) and end-to-end integration test suite. |

> **Pragmatic scope note:** The bundled U-Net (`unet_synth.ovtmlw`) and CQT CNN (`cqt_cnn_synth.ovtmlw`) weights are trained end-to-end in pure C++20 on deterministic synthetic datasets as working ground-up benchmarks. Studio-grade separation and transcription on commercial multitrack recordings require training on large real datasets (e.g., MUSDB18, MAESTRO, GuitarSet) or plugging pretrained HTDemucs/Basic Pitch ONNX models into the optional runtime hooks.

## Branch Structure

- `main`: Project docs, engineering plan, architecture contract, and literature notes.
- `dev/overtone`: Integration branch containing all merged feature branches and the CLI.
- `feat/core-dsp`, `feat/spectral-cqt`, `feat/ml-engine`
- `feat/stage1-recognition`, `feat/stage2-separation`, `feat/stage2-unet-trainer`
- `feat/stage3-transcription`, `feat/stage3-cnn-trainer`, `feat/stage4-sheet-tabs`
- `feat/cli-integration`

## Build, Test, and Demo (MSYS2 MinGW-w64 / CMake)

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
ctest --test-dir build --output-on-failure
.\build\cli\overtone.exe demo out\demo
```

## CLI Usage

```powershell
overtone index tracks.fpdb song.wav "My Song"
overtone recognize tracks.fpdb clip.wav
overtone separate mix.wav stems\ --backend hpss|unet
overtone transcribe song.wav out.mid --backend yin|poly|cnn
overtone score song.wav score.musicxml --instrument guitar|dropd|bass|ukulele --backend yin|poly|cnn
overtone pipeline mix.wav out\ --instrument guitar --sep unet --transcribe cnn
overtone demo out\demo
```

## Documentation

- [docs/PLAN.md](docs/PLAN.md) — Roadmap and pragmatic ground-up trade-offs.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Shared types, module boundaries, and Google C++ Style Guide conventions.
- [docs/research/README.md](docs/research/README.md) — Literature references and parameter specifications.

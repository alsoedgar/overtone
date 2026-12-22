# MusicNoteAI Engineering Plan

## Goal
Build a technically rigorous, accurate, ground-up **C++20** system that turns raw audio into:
1. Recognizable acoustic fingerprints (Shazam-style),
2. Separated stems (vocals, bass, drums, other),
3. Symbolic MIDI note events (onsets, pitches, velocities, pitch bends), and
4. Playable sheet music (MusicXML 4.0) and instrument tablature (Viterbi-optimized guitar/bass/ukulele tabs).

## Pragmatic Ground-Up Strategy

| Stage | Ground-Up Build (Always Compiled, Zero Deps) | Optional Pretrained ML Path |
| --- | --- | --- |
| Core DSP | WAV PCM16/PCM24/float32 I/O, windowed-sinc resampling, radix-2 Cooley-Tukey FFT/IFFT, COLA-normalized STFT/ISTFT, spectral flux, pitch utilities | None needed |
| 1. Recognition | Avery Wang (2003) constellation peak map, target-zone 32-bit combinatorial hashing, binary database persistence, time-offset histogram matching | Zero ML required |
| 2. Separation | Fitzgerald (2010) HPSS median filtering + Wiener soft masks + band/centroid stem routing | `OnnxDemucsSeparator` (`HTDemucs` exported via `demucs-onnx` to ONNX Runtime C++) |
| 3. Transcription | Spectral-flux onset detector, YIN (2002) monophonic tracker, iterative harmonic-salience polyphonic transcriber, Basic Pitch 3-head C++ decoder, SMF MIDI Format 0 writer | `OnnxBasicPitchTranscriber` (Basic Pitch ONNX Runtime C++) |
| 4. Sheet Music & Tabs | Ellis (2007) DP beat tracker, Krumhansl-Schmuckler 24-key estimator, dynamic quantization + tie splitting, Viterbi DP fretboard fingering solver, MusicXML 4.0 + ASCII tab export | Zero ML required |

## Milestones

1. **M0 — Repo & Architecture (`main` -> `dev/musicnoteai`)**: Branch topology, research notes, shared contract.
2. **M1 — Core DSP Foundation (`feat/core-dsp` -> `dev/musicnoteai`)**: `mna_core` static library + unit tests (FFT impulse/Parseval/roundtrip, STFT/ISTFT COLA error `< 1e-4`, WAV read/write bit-exactness, resampling, pitch math).
3. **M2 — Parallel Stage Development** (four isolated feature branches):
   - `feat/stage1-recognition`: Recognition index, noise/offset-invariance tests.
   - `feat/stage2-separation`: HPSS/Wiener separation, energy conservation & transient/tonal isolation tests, ONNX scaffold.
   - `feat/stage3-transcription`: Monophonic YIN accuracy (`< 5 cents`), polyphonic chord detection, MIDI binary writer validation, Basic Pitch post-processor unit tests.
   - `feat/stage4-sheet-tabs`: Beat tracking BPM accuracy (`±1.5 BPM`), K-S key estimation, Viterbi fretboard playability constraints, MusicXML 4.0 structural validity, ASCII tab output.
4. **M3 — Integration (`feat/cli-integration` -> `dev/musicnoteai`)**: Unified `musicnoteai` CLI + synthetic multi-instrument end-to-end pipeline test.
5. **M4 — GitHub Sync & Next Steps**: Push `main`, `dev/musicnoteai`, and all `feat/*` branches to `alsoedgar/musicnoteai` once authenticated via `gh auth login`. Optional future milestones: benchmark on MUSDB18 / MAESTRO / GuitarSet, wire pre-exported HTDemucs & Basic Pitch ONNX weights, add real-time microphone capture (miniaudio/PortAudio).

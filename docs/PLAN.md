# Overtone Engineering Plan

## Goal
Build a rigorous, fast, zero-dependency **C++20** engine that turns audio into:
1. Acoustic fingerprints (Shazam-style),
2. Separated stems (vocals, bass, drums, other),
3. Symbolic MIDI note events (onsets, pitches, velocities, pitch bends),
4. Playable sheet music (MusicXML 4.0 with optional `<harmony>`) and Viterbi-optimized tabs, and
5. Live visual feedback (terminal ANSI/plain view and optional loopback studio web UI) showing noise/stem decomposition, dominant frequencies/cents, active notes, and scrolling notation.

## Completed Milestones

1. **Core DSP, Spectral & ML Engine (`ovt_core`, `ovt_spectral`, `ovt_ml`)**: Hardened WAV I/O, magic-byte `AudioDecoder` with safe no-shell `ffmpeg` fallback, lock-free SPSC `AudioRingBuffer` & streaming frame sources, cached `FftPlan` + real-FFT, polyphase sinc resampling, CQT, tuning cents estimator, vectorized `Conv2d` & inference fast paths, AdamW, and `OVTMLW01` serialization.
2. **Stage 1 — Recognition (`ovt_recognition`)**: Constellation peak picking with DC removal, log-band selection, adaptive local thresholding, spread target-zone pairing, `dt±1` neighbor lookup, smoothed offset centroid, and `OVTFPDB1` v1/v2 binary persistence.
3. **Stage 2 — Separation (`ovt_separation`, `ovt_unet_separator`)**: Two-pass sliding-window median HPSS with `mono_vocal_weight` & diagnostics, compact pure-C++20 2D spectral U-Net (`unet_synth.ovtmlw`), and optional ONNX Runtime HTDemucs interface.
4. **Stage 3 — Transcription (`ovt_transcription`, `ovt_cnn_transcriber`)**: Onset detector, YIN pitch tracker (running median), cached-template polyphonic salience transcriber, compact pure-C++20 CQT pitch/onset CNN (`cqt_cnn_synth.ovtmlw`), Basic Pitch 3-head decoder, and SMF Format 0 MIDI writer.
5. **Stage 4 — Notation, Chords & Tabs (`ovt_notation`)**: Ellis DP beat tracker, peak-picked chroma & K-S key estimator, Viterbi chord estimator, rhythmic quantizer with barline ties, Viterbi fretboard solver, MusicXML 4.0 exporter (`<harmony>` optional), and wrapped + scrolling ASCII tab renderers.
6. **Live Analysis & Dual Visualizers (`ovt_analysis`, `ovt_terminal_viz`, `ovt_web_ui`)**: `LiveAnalyzer` snapshot + JSON serializer, zero-dep ANSI/UTF-8 & plain terminal visualizer (`overtone live`), and optional loopback HTTP/SSE studio-rack + parchment-score SVG UI with browser mic input (`overtone serve`).
7. **Unified CLI & Integration (`cli/`)**: `index`, `recognize`, `separate`, `transcribe`, `score`, `pipeline`, `live`, `serve`, `demo` with mono/empty-`other` fallback and MusicXML error checks.

## Next Steps

- **Real-world model accuracy**: Wire `OnnxDemucsSeparator` and `OnnxBasicPitchTranscriber` into CLI flags and benchmark against exported HTDemucs/Basic Pitch ONNX weights, or train expanded C++20 checkpoints on MUSDB18 / MAESTRO / GuitarSet.
- **Native live capture**: Optionally integrate single-header `miniaudio` (Windows WASAPI loopback + mic capture, `-lole32 -lksuser -lwinmm`) feeding `overtone::core::AudioRingBuffer` and streaming causal HPSS/CQT snapshots into `overtone live` / `overtone serve`.
- **Optional native audio codecs & SIMD/OpenMP**: Add opt-in header decoders (`dr_mp3`, `dr_flac`, `stb_vorbis`) behind CMake flags for compressed files without `ffmpeg`, plus optional `OVERTONE_ENABLE_OPENMP` parallelism.
- **CI & Packaging**: Add GitHub Actions build/test workflows (Linux/Windows) and CMake install/static-runtime options.

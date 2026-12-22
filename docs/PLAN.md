# Overtone Engineering Plan

## Goal
Build a rigorous, fast, zero-dependency-by-default **C++20** engine that turns
audio into:
1. Acoustic fingerprints (Shazam-style),
2. Separated stems (vocals, bass, drums, other),
3. Symbolic MIDI note events (onsets, pitches, velocities, pitch bends),
4. Playable sheet music (MusicXML 4.0 with optional `<harmony>`) and
   Viterbi-optimized tabs, and
5. Live visual feedback (terminal ANSI/plain view and optional loopback studio
   web UI) showing noise/stem decomposition, dominant frequencies/cents, active
   notes, and scrolling notation.

## Completed Milestones (v0.4 / v0.5)

1. **Core DSP, Spectral & ML Engine (`ovt_core`, `ovt_spectral`, `ovt_ml`)**:
   Hardened WAV I/O, magic-byte `AudioDecoder` with safe no-shell `ffmpeg`
   fallback, lock-free SPSC `AudioRingBuffer` & streaming frame sources, cached
   `FftPlan` + real-FFT, polyphase sinc resampling, CQT, tuning cents estimator,
   vectorized `Conv2d` & inference fast paths, AdamW, and `OVTMLW01`
   serialization.
2. **Stage 1 — Recognition (`ovt_recognition`)**: Constellation peak picking
   with DC removal, log-band selection, adaptive local thresholding, spread
   target-zone pairing, `dt±1` neighbor lookup, smoothed offset centroid, and
   `OVTFPDB1` v1/v2 binary persistence.
3. **Stage 2 — Separation (`ovt_separation`, `ovt_unet_separator`)**: Two-pass
   sliding-window median HPSS with `mono_vocal_weight` & diagnostics, compact
   pure-C++20 2D spectral U-Net (`unet_synth.ovtmlw`), and optional
   `OnnxDemucsSeparator` (HTDemucs external-STFT) with cached `Ort::Env` /
   `Ort::Session` and I/O names behind a mutex-guarded pimpl.
4. **Stage 3 — Transcription (`ovt_transcription`, `ovt_cnn_transcriber`)**:
   Onset detector, YIN pitch tracker (running median), cached-template polyphonic
   salience transcriber, compact pure-C++20 CQT pitch/onset CNN
   (`cqt_cnn_synth.ovtmlw`), Basic Pitch 3-head decoder, SMF Format 0 MIDI
   writer, and optional `OnnxBasicPitchTranscriber` with cached `Ort::Env` /
   `Ort::Session`, shape-based head resolution for `nmp.onnx`
   (`StatefulPartitionedCall:{0,1,2}`), and drift-free `86 * 256` hop alignment.
5. **Stage 4 — Notation, Chords & Tabs (`ovt_notation`)**: Ellis DP beat
   tracker, peak-picked chroma & K-S key estimator, Viterbi chord estimator,
   rhythmic quantizer with barline ties, Viterbi fretboard solver, MusicXML 4.0
   exporter (`<harmony>` optional), and wrapped + scrolling ASCII tab renderers.
6. **Live Analysis & Dual Visualizers (`ovt_analysis`, `ovt_terminal_viz`,
   `ovt_web_ui`, `web/`)**: `LiveAnalyzer` snapshot + JSON serializer (with
   `"onnx"` backend dispatch), zero-dep ANSI/UTF-8 & plain terminal visualizer
   (`overtone live`), loopback HTTP/SSE server (`overtone serve`) with
   CSRF/host/CSP checks, static `web/dist/` serving (`Cache-Control` + MIME +
   traversal guards), upload/re-analysis/note-edit endpoints, and compliant
   multi-provider URL import (`url_guard` for YouTube, SoundCloud, Bandcamp,
   Vimeo via opt-in `--allow-ytdlp`, SSRF-guarded direct public audio URLs, and
   Spotify public oEmbed metadata + live Tab Audio capture fallback). Paired with
   the Vite 6 + TypeScript + **VexFlow 5** studio frontend (`web/`): hardware
   graphite + parchment theme, `ResizeObserver` DPR canvases, Capo `0–12`
   display shift, synced chord strip, and pitch-bend rendering.
7. **Native Live Audio Capture (`ovt_audio_capture`)**: Optional single-header
   `miniaudio` capture module (`-DOVERTONE_USE_MINIAUDIO=ON`) supporting
   microphone and Windows WASAPI loopback into `overtone::core::AudioRingBuffer`,
   wired into `overtone live --input mic|loopback [--device N]` with a rolling
   sliding-window buffer and clean `SIGINT`/`SIGTERM`/`--max-frames` shutdown.
8. **Offline ML Training, Pretrained Fetch & Benchmarks (`ml/`)**: PyTorch
   training and ONNX export scripts (`ml/training/`), `prepare_guitarset.py`
   (Zenodo GuitarSet CC-BY-4.0 helper), `fetch_pretrained_onnx.py` (Apache-2.0
   Basic Pitch `nmp.onnx` and MIT HTDemucs 4s/6s fp16-weights downloaders), and
   `ml/benchmarks/eval_overtone.py` (SDR/SI-SDR, frame/onset F1, BPM, key, RTF).
9. **Unified CLI & Integration (`cli/`)**: `index`, `recognize`, `separate`,
   `transcribe`, `score`, `pipeline`, `live`, `serve`, `demo` with mono /
   empty-`other` fallback, MusicXML error checks, `--input mic|loopback` live
   capture wiring, and `--backend onnx` / `--sep onnx` / `--transcribe onnx`
   selection (with explicit rebuild errors when ONNX Runtime or `miniaudio` is
   disabled).

## Next Steps (v0.6+)

- **MinGW ONNX Runtime C++ SDK integration**: Generate `libonnxruntime.a` via
  `gendef`/`dlltool` (or dynamic `LoadLibraryW` + `OrtGetApiBase`) against
  `onnxruntime-win-x64-1.32.0`, compile/test `-DOVERTONE_USE_ONNXRUNTIME=ON`
  against `basic_pitch_nmp.onnx`, and extend `OnnxDemucsSeparator` for 6-stem
  `htdemucs_6s` (isolated guitar stem).
- **Align `ml/training/train_*_onnx.py` contracts**: Update `train_separator_onnx.py`
  to externalize STFT/ISTFT and Demucs stem order `[drums, bass, other, vocals]`,
  fix frequency pooling and sliding-window cropping in
  `train_transcriber_onnx.py`, and benchmark trained checkpoints on GuitarSet
  and MUSDB18-7-WAV via `ml/benchmarks/eval_overtone.py`.
- **Optional native audio codecs & SIMD/OpenMP**: Vendor public-domain
  `dr_mp3.h`, `dr_flac.h`, and `stb_vorbis.c` in an isolated C++20 TU for
  compressed decoding without `ffmpeg`, plus optional `OVERTONE_ENABLE_OPENMP`
  parallelism.
- **Causal streaming live analysis**: Replace full sliding-window `LiveAnalyzer`
  rebuilds during `--input mic|loopback` with incremental causal HPSS/CQT
  updates fed directly from `AudioRingBuffer` and expose native capture inside
  `overtone serve`.

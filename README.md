# Overtone

A modular, zero-dependency **C++20** audio analysis, recognition, separation, transcription, and live sheet-music/tablature engine built from first principles—including cached FFT/real-FFT and octave-decimated CQT transforms, pure C++20 backpropagation/Adam training, trained compact neural checkpoints, optional terminal and local loopback browser visualizers, and optional ONNX Runtime hooks for larger pretrained models.

## Module Overview

| Module | Library Target | What Is Built |
| --- | --- | --- |
| `core/` | `ovt_core` | Hardened PCM8/16/24/32 & float32 WAV I/O, magic-byte `AudioDecoder` with safe no-shell `ffmpeg` fallback (MP3/FLAC/OGG/M4A), lock-free SPSC `AudioRingBuffer` & streaming frame sources, cached `FftPlan` + real-FFT, polyphase sinc resampling, COLA-normalized STFT/ISTFT, spectral flux, pitch utilities, additive synth, test harness. |
| `modules/spectral/` | `ovt_spectral` | Octave-decimated CQT, harmonic CQT, parabolic & phase-vocoder peak refinement, cents error helper, and global tuning offset estimation. |
| `modules/ml/` | `ovt_ml` | Contiguous NCHW `Tensor`, `Linear`, `Conv2d` (vectorized interior SAXPY), `MaxPool2d2x2`, `Upsample2dNearest` (exact 2× fast path), inference-only `ForwardInference`/`ForwardInPlace`, losses, AdamW optimizer, and `OVTMLW01` checkpoint I/O. |
| `modules/recognition/` | `ovt_recognition` | Avery Wang (2003) constellation peak picking with DC removal, log-band selection, adaptive local thresholding, spread target-zone pairing, `dt±1` neighbor matching, IDF weighting, smoothed centroid offset voting, and `OVTFPDB1` v1/v2 binary persistence. |
| `modules/separation/` | `ovt_separation` | Two-pass sliding-window median HPSS with Wiener soft masks (low-RAM single-stem-at-a-time synthesis), stereo mid/side vocal weighting, configurable `mono_vocal_weight`, `SeparateWithDiagnostics`, plus optional ONNX Runtime overlap-add stereo separator (`-DOVERTONE_USE_ONNXRUNTIME=ON`). |
| `modules/unet_separator/` | `ovt_unet_separator` | Compact 7,220-parameter pure C++20 2D spectral U-Net (`models/unet_synth.ovtmlw`, 29.3 KB; held-out mean SDR `0.46 -> 7.59 dB`). |
| `modules/transcription/` | `ovt_transcription` | Spectral-flux onset detector (robust upper-percentile normalization), FFT-accelerated YIN pitch tracker (running median, bend pruning), cached-template harmonic-salience polyphonic transcriber, Basic Pitch 3-head C++ decoder (1-frame dropout bridging, sliding 43,844-sample ONNX windows), and atomic SMF Format 0 MIDI writer with refcounted pitch bends. |
| `modules/cnn_transcriber/` | `ovt_cnn_transcriber` | Compact 13,390-parameter pure C++20 3-channel CQT pitch & onset CNN (`models/cqt_cnn_synth.ovtmlw`, 54.0 KB; frame F1 `0.940`, note-onset F1 `0.923`). |
| `modules/notation/` | `ovt_notation` | Ellis (2007) DP beat tracker, peak-picked `ComputeChromaProfile`, Krumhansl-Schmuckler 24-key estimator, Viterbi chord estimator, dynamic rhythmic quantizer with barline tie splitting, Viterbi fretboard optimizer (`guitar`/`dropd`/`bass`/`ukulele`), MusicXML 4.0 exporter (with optional `<harmony>` chords), and wrapped + scrolling ASCII tab renderers. |
| `modules/analysis/` | `ovt_analysis` | Shared `AnalysisSnapshot` data contract, RFC 8259 JSON serializer, and `LiveAnalyzer` exposing live waveform, FFT spectrum, H/P/N + 4-stem breakdown, dominant Hz/note/cents peaks, active notes, chord estimate, and scrolling tab/score window. |
| `modules/terminal_viz/` | `ovt_terminal_viz` | Zero-dependency ANSI/UTF-8 and plain-ASCII live terminal visualizer with Windows VT/UTF-8 handling, `NO_COLOR`/TTY fallback, and toggleable scrolling guitar tab. |
| `modules/audio_capture/` | `ovt_audio_capture` | Optional (`-DOVERTONE_USE_MINIAUDIO=ON`) native microphone and Windows WASAPI loopback capture via vendored single-header `miniaudio.h` (MIT-0/public domain), streaming float32 frames into `core::AudioRingBuffer`. |
| `modules/web_ui/` | `ovt_web_ui` | Optional (`-DOVERTONE_BUILD_WEB=ON`, default `ON`) loopback HTTP/1.1 + SSE server with CSRF/Host/CSP protection, tracked thread shutdown, HTTP Range (`206`/`416`/`304`), optional `web/dist` static serving (TypeScript + Vite + VexFlow 5 studio UI), and zero-dep embedded HTML fallback. |
| `web/` | — | Standalone TypeScript + Vite + VexFlow 5 studio UI featuring paired engraved staff + guitar tab rendering, key signatures, beams, `devicePixelRatio` canvas spectrum/waveform, GPU-composited peak-hold stem meters, keyboard/ARIA accessibility, and `prefers-reduced-motion` support. |
| `ml/training/` | — | Offline PyTorch training & ONNX export pipelines for 4-stem stereo separation (`train_separator_onnx.py`) and wide-range MIDI 28–88 transcription (`train_transcriber_onnx.py`). |
| `cli/` | `overtone` | Unified CLI (`index`, `recognize`, `separate`, `transcribe`, `score`, `pipeline`, `live`, `serve`, `demo`, `--version`) and end-to-end integration tests. |

> **Scope note:** Bundled U-Net (`unet_synth.ovtmlw`) and CQT CNN (`cqt_cnn_synth.ovtmlw`) checkpoints are trained in pure C++20 on deterministic synthetic datasets as working benchmarks. Studio-grade separation/transcription on commercial recordings requires training on real aligned corpora (e.g., MUSDB18, MAESTRO, GuitarSet) or plugging exported HTDemucs/Basic Pitch ONNX models into `-DOVERTONE_USE_ONNXRUNTIME=ON`.

## Build & Test (MSYS2 MinGW-w64 / CMake)

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
ctest --test-dir build --output-on-failure
.\build\cli\overtone.exe demo out\demo
```

On Windows, use a DirectML-enabled ONNX Runtime with matching headers and library, and configure with `-DOVERTONE_USE_ONNXRUNTIME=ON`. Set `-DOVERTONE_DIRECTML_DLL=<path-to-DirectML.dll>` to copy that DLL next to `overtone.exe` after build. This option does not download or enable a GPU runtime by itself; test binaries still need the DLL directory on `PATH`. A listed provider is not proof of session use, and unsupported sessions may fall back to CPU.

To build with the optional TypeScript + VexFlow 5 UI served by `overtone serve`:

```powershell
npm --prefix web install
npm --prefix web run build
```

To build with native microphone and Windows WASAPI loopback capture:

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DOVERTONE_USE_MINIAUDIO=ON
```

To build without the optional loopback browser UI server:

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DOVERTONE_BUILD_WEB=OFF
```

On Windows outside MSYS2, ensure `C:\msys64\mingw64\bin` is on `PATH` (for `libgcc_s_seh-1.dll` and `libstdc++-6.dll`).

## CLI Usage

```powershell
overtone index tracks.fpdb song.wav "My Song"
overtone recognize tracks.fpdb clip.wav
overtone separate mix.wav stems\ --backend hpss|unet [--model path]
overtone transcribe song.wav out.mid --backend yin|poly|cnn [--model path]
overtone score song.wav score.musicxml --instrument guitar|dropd|bass|ukulele --backend yin|poly|cnn [--chords]
overtone pipeline mix.wav out\ --instrument guitar --sep hpss|unet --transcribe yin|poly|cnn [--sep-model path] [--transcribe-model path] [--chords]
overtone live song.wav [--viz ansi|plain] [--no-color] [--no-tab] [--fps 12] [--loop] [--json-out stream.ndjson|-]
overtone serve [song.wav] [--host 127.0.0.1] [--port 8765] [--no-open] [--allow-ytdlp] [--sep hpss|unet] [--transcribe yin|poly|cnn]
overtone demo out\demo
```

### Interactive Studio Web UI (`overtone serve`)
- Starts with your audio file or the built-in demo riff when no file is passed.
- **Upload & Record**: drag-and-drop or browse WAV/MP3/FLAC/OGG/Opus/M4A/WebM files (up to 64 MB), or record a riff straight from your mic (`Record Clip` encodes mono PCM16 WAV in-browser for zero-dependency analysis).
- **Audio Replay & Stem Audition**: real `<audio>` playback synced to the playhead via HTTP `Range` (`206`), switch between `Mix` / `Vocals` / `Bass` / `Drums` / `Other`, adjust speed (`0.5x–2.0x`), click any note/fret/measure to seek, and loop `[A..B]` regions.
- **Interactive Note & Tab Editor**: select notes/frets with mouse or `←`/`→`, adjust pitch `±1`/`±12` (`↑`/`↓`), shift strings preserving pitch, edit fret numbers directly (`0..24`), nudge start/duration, add/delete notes, undo/redo (`Ctrl+Z`/`Ctrl+Y`), preview with the built-in Web Audio plucked synth (`Preview Tone` / `Play Edited`), run `Auto-Fret (Viterbi)`, save edits back to C++, and export updated **MusicXML 4.0** and **SMF MIDI**.
- **URL / Search Bar**: song names return safe YouTube/Spotify search links; Spotify URLs clearly report DRM protection and link to `Tab Audio` live capture; YouTube URLs require explicit `--allow-ytdlp` plus user-installed `yt-dlp` and `ffmpeg` on `PATH` and permission confirmation (no cookies or bypass flags).

### Audio Input Notes
- **Local files**: WAV (`PCM 8/16/24/32` and `IEEE float32`) decodes natively with zero external dependencies. MP3, FLAC, OGG, Opus, M4A, and WebM decode automatically through `ffmpeg` if installed on `PATH`.
- **Live microphone & loopback**: `overtone serve` supports browser `Live Mic` and `Tab Audio` capture via the Web Audio API. For native C++ microphone and Windows WASAPI loopback capture, configure with `-DOVERTONE_USE_MINIAUDIO=ON` to enable `modules/audio_capture/`.
- **Streaming services (Spotify / YouTube)**: Spotify DRM and API terms forbid stream ripping, permanent caching, or audio extraction. To analyze audio you are legally listening to in real time without ripping files, use `Tab Audio` or native WASAPI loopback (`ovt_audio_capture`). Direct YouTube import requires opting in with `--allow-ytdlp` plus user-installed `yt-dlp` and `ffmpeg` on `PATH` and permission confirmation (no cookies or bypass flags).

## Documentation

- [docs/PLAN.md](docs/PLAN.md) — Roadmap, completed milestones, and future work.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Shared types, module boundaries, CMake options, and Google C++ Style Guide conventions.
- [docs/research/README.md](docs/research/README.md) — Literature references and parameter specifications.

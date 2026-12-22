# Overtone

A modular, zero-dependency **C++20** audio analysis, recognition, separation, transcription, and live sheet-music/tablature engine built from first principles—including cached FFT/real-FFT and octave-decimated CQT transforms, pure C++20 backpropagation/Adam training, trained compact neural checkpoints, optional terminal and local loopback browser visualizers, and optional ONNX Runtime hooks for larger pretrained models.

## Module Overview

| Module | Library Target | What Is Built |
| --- | --- | --- |
| `core/` | `ovt_core` | Hardened PCM8/16/24/32 & float32 WAV I/O, magic-byte `AudioDecoder` with safe no-shell `ffmpeg` fallback (MP3/FLAC/OGG/M4A), lock-free SPSC `AudioRingBuffer` & streaming frame sources, cached `FftPlan` + real-FFT, polyphase sinc resampling, COLA-normalized STFT/ISTFT, spectral flux, pitch utilities, additive synth, test harness. |
| `modules/spectral/` | `ovt_spectral` | Octave-decimated CQT, harmonic CQT, parabolic & phase-vocoder peak refinement, cents error helper, and global tuning offset estimation. |
| `modules/ml/` | `ovt_ml` | Contiguous NCHW `Tensor`, `Linear`, `Conv2d` (vectorized interior SAXPY), `MaxPool2d2x2`, `Upsample2dNearest` (exact 2× fast path), inference-only `ForwardInference`/`ForwardInPlace`, losses, AdamW optimizer, and `OVTMLW01` checkpoint I/O. |
| `modules/recognition/` | `ovt_recognition` | Avery Wang (2003) constellation peak picking with DC removal, log-band selection, adaptive local thresholding, spread target-zone pairing, `dt±1` neighbor matching, IDF weighting, smoothed centroid offset voting, and `OVTFPDB1` v1/v2 binary persistence. |
| `modules/separation/` | `ovt_separation` | Two-pass sliding-window median HPSS with Wiener soft masks, stereo mid/side vocal weighting, configurable `mono_vocal_weight`, `SeparateWithDiagnostics` (harmonic/percussive ratios & spectral flatness), plus optional ONNX Runtime HTDemucs interface (`-DOVERTONE_USE_ONNXRUNTIME=ON`). |
| `modules/unet_separator/` | `ovt_unet_separator` | Compact 7,220-parameter pure C++20 2D spectral U-Net (`models/unet_synth.ovtmlw`, 29.3 KB; held-out mean SDR `0.46 -> 7.59 dB`). |
| `modules/transcription/` | `ovt_transcription` | Spectral-flux onset detector, FFT-accelerated YIN pitch tracker (running median), cached-template harmonic-salience polyphonic transcriber, Basic Pitch 3-head C++ decoder, optional ONNX Runtime interface, and SMF Format 0 MIDI writer. |
| `modules/cnn_transcriber/` | `ovt_cnn_transcriber` | Compact 13,390-parameter pure C++20 3-channel CQT pitch & onset CNN (`models/cqt_cnn_synth.ovtmlw`, 54.0 KB; frame F1 `0.940`, note-onset F1 `0.923`). |
| `modules/notation/` | `ovt_notation` | Ellis (2007) DP beat tracker, peak-picked `ComputeChromaProfile`, Krumhansl-Schmuckler 24-key estimator, Viterbi chord estimator, dynamic rhythmic quantizer with barline tie splitting, Viterbi fretboard optimizer (`guitar`/`dropd`/`bass`/`ukulele`), MusicXML 4.0 exporter (with optional `<harmony>` chords), and wrapped + scrolling ASCII tab renderers. |
| `modules/analysis/` | `ovt_analysis` | Shared `AnalysisSnapshot` data contract, RFC 8259 JSON serializer, and `LiveAnalyzer` exposing live waveform, FFT spectrum, H/P/N + 4-stem breakdown, dominant Hz/note/cents peaks, active notes, chord estimate, and scrolling tab/score window. |
| `modules/terminal_viz/` | `ovt_terminal_viz` | Zero-dependency ANSI/UTF-8 and plain-ASCII live terminal visualizer with Windows VT/UTF-8 handling, `NO_COLOR`/TTY fallback, and toggleable scrolling guitar tab. |
| `modules/web_ui/` | `ovt_web_ui` | Optional (`-DOVERTONE_BUILD_WEB=ON`, default `ON`) loopback HTTP/1.1 + SSE server serving an embedded studio-rack analyzer & toggleable parchment-score SVG viewer (waveform, scrolling spectrum waterfall, H/P/N + stem meters, Hz/cents table, live browser mic input, sheet music/guitar tab toggle, MusicXML download). |
| `cli/` | `overtone` | Unified CLI (`index`, `recognize`, `separate`, `transcribe`, `score`, `pipeline`, `live`, `serve`, `demo`) and end-to-end integration tests. |

> **Scope note:** Bundled U-Net (`unet_synth.ovtmlw`) and CQT CNN (`cqt_cnn_synth.ovtmlw`) checkpoints are trained in pure C++20 on deterministic synthetic datasets as working benchmarks. Studio-grade separation/transcription on commercial recordings requires training on real aligned corpora (e.g., MUSDB18, MAESTRO, GuitarSet) or plugging exported HTDemucs/Basic Pitch ONNX models into `-DOVERTONE_USE_ONNXRUNTIME=ON`.

## Build & Test (MSYS2 MinGW-w64 / CMake)

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
ctest --test-dir build --output-on-failure
.\build\cli\overtone.exe demo out\demo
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
- **Upload & Record**: drag-and-drop or browse WAV/MP3/FLAC/OGG/M4A files (up to 64 MB), or record a riff straight from your mic (`Record Clip` encodes mono PCM16 WAV in-browser for zero-dependency analysis).
- **Audio Replay & Stem Audition**: real `<audio>` playback synced to the playhead via HTTP `Range` (`206`), switch between `Mix` / `Vocals` / `Bass` / `Drums` / `Other`, adjust speed (`0.5x–2.0x`), click any note/fret/measure to seek, and loop `[A..B]` regions.
- **Interactive Note & Tab Editor**: select notes/frets with mouse or `←`/`→`, adjust pitch `±1`/`±12` (`↑`/`↓`), shift strings preserving pitch, edit fret numbers directly (`0..24`), nudge start/duration, add/delete notes, undo/redo (`Ctrl+Z`/`Ctrl+Y`), preview with the built-in Web Audio plucked synth (`Preview Tone` / `Play Edited`), run `Auto-Fret (Viterbi)`, save edits back to C++, and export updated **MusicXML 4.0** and **SMF MIDI**.
- **URL / Search Bar**: song names return safe YouTube/Spotify search links; Spotify URLs clearly report DRM protection and link to `Tab Audio` live capture; YouTube URLs require explicit `--allow-ytdlp` plus user-installed `yt-dlp` and `ffmpeg` on `PATH` and permission confirmation (no cookies or bypass flags).

### Audio Input Notes
- **Local files**: WAV (`PCM 8/16/24/32` and `IEEE float32`) decodes natively with zero external dependencies. MP3, FLAC, OGG, Opus, and M4A decode automatically through `ffmpeg` if installed on `PATH`.
- **Live microphone**: `overtone serve` includes a built-in browser `Mic Input` button using the Web Audio API for live waveform, waterfall, and pitch/cents readouts. Native C++ microphone and Windows WASAPI loopback capture can plug directly into `overtone::core::AudioRingBuffer` (e.g., via single-header `miniaudio` linked with `-lole32 -lksuser -lwinmm`).
- **Streaming services (Spotify / YouTube)**: Spotify DRM and API terms forbid stream ripping, permanent caching, or audio extraction. To analyze audio you are legally listening to in real time without ripping files, capture via microphone or ephemeral WASAPI loopback into `AudioRingBuffer`. For YouTube/web media you own or have rights to process, convert locally to WAV/MP3 before passing the file to Overtone.

## Documentation

- [docs/PLAN.md](docs/PLAN.md) — Roadmap, completed milestones, and future work.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Shared types, module boundaries, CMake options, and Google C++ Style Guide conventions.
- [docs/research/README.md](docs/research/README.md) — Literature references and parameter specifications.

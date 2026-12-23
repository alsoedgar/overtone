# Overtone

A modular, zero-dependency **C++20** audio analysis, recognition, separation, transcription, and live sheet-music/tablature engine built from first principles—including cached FFT/real-FFT and octave-decimated CQT transforms, pure C++20 backpropagation/Adam training, trained compact neural checkpoints, optional terminal and local loopback browser visualizers, and optional ONNX Runtime hooks for larger pretrained models.

## Quick Start (Zero Manual Tool Installs)

Right after cloning or downloading, launch Overtone with a single command — no admin rights or manual `PATH` edits required:

- **Windows:** double-click `start-overtone.bat` (or run `.\start-overtone.bat` in a terminal)
- **macOS / Linux:** run `./start-overtone.sh`

On first run, the launcher finds the newest `overtone` binary (or builds it if CMake is available), builds `web/dist` if `npm` is installed, downloads portable `yt-dlp` and `ffmpeg` into the gitignored local `tools/` directory if missing from `tools/`, `.venv/`, `PATH`, or package managers, and opens the Studio UI.

- Pass `-Offline` (Windows) / `--offline` (macOS/Linux) or `-SkipTools` / `--skip-tools` to skip downloads — offline mode still works for WAV files, browser-decoded audio uploads, and Tab Audio capture.
- Pass `-WithCaptions` / `--with-captions` to also set up `.venv` with `faster-whisper==1.2.1` and cache `tiny.en`.
- Pass `-WithOnnx` / `--with-onnx` to also download ONNX Runtime (DirectML GPU on Windows), pretrained 6-stem `htdemucs_6s_fp16weights.onnx`, and `basic_pitch_nmp.onnx`.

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

### ONNX Runtime + GPU (6-Stem Piano Detection)

CMake defaults to `-DOVERTONE_USE_ONNXRUNTIME=AUTO`, automatically enabling ONNX Runtime (and copying `onnxruntime.dll`, `DirectML.dll`, `onnxruntime_providers_shared.dll`, and optional `onnxruntime_providers_cuda.dll` next to executables on Windows) whenever `tools/onnxruntime/`, `third_party/onnxruntime/`, or `ONNXRUNTIME_ROOT` contains matching headers and libraries. If absent in `AUTO` mode, Overtone builds cleanly without ONNX Runtime. Pass `ON` to require it or `OFF` to disable it.

Set up DirectML GPU acceleration and pretrained 6-stem (`htdemucs_6s_fp16weights.onnx`, keeping `guitar` and `piano` as separate stems) + Basic Pitch (`basic_pitch_nmp.onnx`) models in one command:

```powershell
# Standalone setup + rebuild
.\scripts\setup-onnx.ps1

# Or set up ONNX + models and launch Studio UI
.\start-overtone.bat -WithOnnx
```

`setup-onnx.ps1` supports `-SkipModels`, `-SkipBuild`, `-Force`, and `-Version <ver>`. On Linux/macOS, run `python3 scripts/bootstrap.py --with-onnx --build-from-source`. At runtime, failing DirectML/CUDA kernels automatically fall back to CPU during both HTDemucs separation and Basic Pitch transcription.

To build with the optional TypeScript + VexFlow 5 UI served by `overtone serve`:

```powershell
npm --prefix web ci
npm --prefix web run typecheck
npm --prefix web test
npm --prefix web run build
```

The server looks for `web/dist/index.html` at startup. If it is missing,
the server uses the embedded UI. Build the frontend and restart the server to
enable all five views. With TypeScript and Vite available,
`npm --prefix web run build:compact` uses a simpler SVG score renderer without VexFlow.

To build with native microphone and Windows WASAPI loopback capture:

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DOVERTONE_USE_MINIAUDIO=ON
```

To build without the optional loopback browser UI server:

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DOVERTONE_BUILD_WEB=OFF
```

On Windows outside MSYS2, ensure `C:\msys64\mingw64\bin` is on `PATH` (for `libgcc_s_seh-1.dll` and `libstdc++-6.dll`).

## VS Code Setup

Open the repository folder in VS Code with the **CMake Tools** extension installed. [CMakePresets.json](CMakePresets.json) provides ready-to-use presets for MSVC, MinGW, and Linux:

| Preset | Toolchain / Generator | Output Directory | Configuration |
| --- | --- | --- | --- |
| `msvc-release` | Visual Studio 16 2019 (`x64`) | `build-msvc/` | `Release` |
| `msvc-debug` | Visual Studio 16 2019 (`x64`) | `build-msvc-debug/` | `Debug` |
| `mingw-release` | MinGW Makefiles | `build/` | `Release` |
| `mingw-debug` | MinGW Makefiles | `build-debug/` | `Debug` |
| `linux-release` | Ninja | `build-linux/` | `Release` |

1. **Configure, build, and test:**
   ```powershell
   cmake --preset msvc-release
   cmake --build --preset msvc-release
   ctest --preset msvc-release
   ```
   (Or select the preset from the CMake Tools status bar in VS Code and run **Build** / **Test**.)
2. **Debug launch:** Run the built `overtone` binary with `serve --no-open --port 8765` (e.g. `.\build-msvc\cli\Release\overtone.exe serve --no-open` or `.\build-debug\cli\overtone.exe serve --no-open`) via your VS Code `launch.json` or Tasks runner.
3. **Frontend (`web/`) dev workflow:**
   ```powershell
   npm --prefix web ci
   npm --prefix web run typecheck
   npm --prefix web test
   npm --prefix web run build
   ```
   For live frontend iteration, start `overtone serve` on port `8765` (or set `$env:OVERTONE_PORT` to match `--port`), then run `npm --prefix web run dev` — Vite proxies `/api/*` requests directly to the running server.

## CLI Usage

```powershell
overtone index tracks.fpdb song.wav "My Song"
overtone recognize tracks.fpdb clip.wav
overtone separate mix.wav stems\ --backend hpss|unet [--model path]
overtone transcribe song.wav out.mid --backend yin|poly|cnn [--model path]
overtone score song.wav score.musicxml --instrument guitar|dropd|bass|ukulele --backend yin|poly|cnn [--chords]
overtone pipeline mix.wav out\ --instrument guitar --sep hpss|unet --transcribe yin|poly|cnn [--sep-model path] [--transcribe-model path] [--chords]
overtone live song.wav [--viz ansi|plain] [--no-color] [--no-tab] [--fps 12] [--loop] [--json-out stream.ndjson|-]
overtone serve [song.wav] [--host 127.0.0.1] [--port 8765] [--no-open] [--no-ytdlp] [--caption-python path] [--caption-model tiny.en|small|path] [--sep hpss|unet] [--transcribe yin|poly|cnn]
overtone demo out\demo
```

### Interactive Studio Web UI (`overtone serve`)

Start on the illustrated home screen. Upload or drop a file, choose **Live
input** to record, or open a studio tool with the current track. The Overtone
logo returns home. Use **Library** or the track title to switch tracks. The
moon button switches to night mode and saves your preference in this browser.

For frontend development, start the local server first. Vite proxies the API
to port 8765 by default. Set `OVERTONE_PORT` to the port passed to `serve`
before running `npm --prefix web run dev` if using another port.

- **Analyzer** displays a frequency curve or waterfall, waveform, active
  frequencies and stem controls. Expand the spectrum for a closer look.
- **Instruments** shows the scrolling piano roll, fretboard and pitch tracker.
- **Score & tab** lets you edit pitch, string, fret, start and duration, undo or
  redo changes, preview edits, run Auto-Fret and export MusicXML or MIDI.
- **Captions** lets you transcribe the current track, use the microphone,
  import LRC timestamps or align pasted lyrics to vocal phrases.
- **Pipeline** shows the processing stages and their output.

Use the player in any view to seek on the waveform, adjust speed, loop a
section or toggle **CC**. The analysis, edits and captions follow local playback.

### Spotify links

1. On Home or under **Add audio**, paste an `open.spotify.com` track, album,
   playlist or episode link or a `spotify:track:...` URI and select **Open**.
   The studio opens shared links directly in the browser without waiting for
   the local import server. It removes sharing parameters before opening.
2. Use the [official Spotify player](https://developer.spotify.com/documentation/embeds)
   or **Open in Spotify** to listen. Availability and preview length depend on
   Spotify. An internet connection is required for the player.
3. Choose **Analyze my file** to load an audio file you have permission to use,
   or **Link to current track** to associate the player with an existing track.
   Reopen or unlink the player from the track header.

Spotify controls its own playback. Overtone does not download, analyze,
transcribe or synchronize with the Spotify stream. Use the local player for
visualizations and timed lyrics. Links and captions stay with each track in
the running server's memory. Export lyrics before stopping the server.

### Local track captions

To set up the optional English model, run these commands once from the project
root with internet access. Reuse an existing Python environment if available.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install faster-whisper==1.2.1
.\.venv\Scripts\python.exe -c "from faster_whisper import WhisperModel; WhisperModel('tiny.en', device='cpu', compute_type='int8')"
```

On macOS or Linux use `python3 -m venv .venv` and `.venv/bin/python`.
For another interpreter pass `--caption-python` to `overtone serve`. For
Korean or another supported language, cache `small` in place of `tiny.en`
in the last command and start the server with `--caption-model small`.
The model option can also point to a local faster-whisper model directory.

In **Captions**, choose the mix or vocals and language, then
**Transcribe track**. This works with loaded files and analyzed recordings. The server
passes audio to local Whisper through a pipe. Inference runs offline on the
CPU and requires a cached model. Check the words and timing, especially for
singing, then export LRC for timestamps or TXT for plain lyrics. Selecting a
line seeks to that point. **Caption mic** uses the browser's speech recognition
instead and may send audio to its speech service.

### Audio inputs

- Upload or drop up to 64 MiB and ten minutes of audio. WAV (PCM 8/16/24/32 or
  IEEE float32) decodes natively. For MP3, FLAC, OGG, Opus, M4A and WebM the
  server can use `ffmpeg` on `PATH`. Without it, the studio converts supported
  local files to mono WAV using browser codecs.
- **Live input** supports microphone and tab audio through Web Audio. Enable
  `OVERTONE_USE_MINIAUDIO` for native microphone and Windows WASAPI loopback.
- Song names return search links. Importing supported videos requires
  permission, confirmation in the UI, `yt-dlp` and `ffmpeg`. Use `--no-ytdlp`
  to disable that importer.

## Documentation

- [docs/PLAN.md](docs/PLAN.md) — Roadmap, completed milestones, and future work.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Shared types, module boundaries, CMake options, and Google C++ Style Guide conventions.
- [docs/research/README.md](docs/research/README.md) — Literature references and parameter specifications.

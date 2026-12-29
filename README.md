# Overtone

A modular, zero-dependency **C++20** audio analysis, recognition, separation, transcription, and live sheet-music/tablature engine built from first principles—including cached FFT/real-FFT and octave-decimated CQT transforms, pure C++20 backpropagation/Adam training, trained compact neural checkpoints, optional terminal and local loopback browser visualizers, and optional ONNX Runtime hooks for larger pretrained models.

## Run the studio

Run from the project root. Use Node.js with npm for the full studio. If no
binary is available, install CMake and a C++20 compiler (on Windows, Visual
Studio Build Tools with Desktop development with C++). The Unix launcher uses
Python 3. Captions also need Python. Allow internet access for initial downloads.

- **Windows:** double-click `start-overtone.bat` (or run `.\start-overtone.bat` in a terminal)
- **macOS / Linux:** run `./start-overtone.sh`

On first run, the launcher finds the newest `overtone` binary (or builds it if CMake is available), builds `web/dist` if `npm` is installed, downloads portable `yt-dlp` and `ffmpeg` into the gitignored local `tools/` directory if missing from `tools/`, `.venv/`, `PATH`, or package managers, and opens the Studio UI.

- Pass `-Offline` (Windows) / `--offline` (macOS/Linux) or `-SkipTools` / `--skip-tools` to skip downloads — offline mode still works for WAV files, browser-decoded audio uploads, and Tab Audio capture.
- Pass `-WithCaptions` / `--with-captions` to also set up `.venv` with `faster-whisper==1.2.1` and cache `tiny.en`.
- Pass `-WithOnnx` / `--with-onnx` to also download ONNX Runtime (DirectML GPU on Windows), pretrained 6-stem `htdemucs_6s_fp16weights.onnx`, and `basic_pitch_nmp.onnx`.

### Choose a launch profile

Pick **one** command. Keep the terminal open while you use the studio. Stop
with Ctrl+C before restarting on the same port. These examples use
[127.0.0.1:8766](http://127.0.0.1:8766/) so saved songs stay on one origin.

| Goal | Windows PowerShell / VS Code terminal | macOS or Linux |
| --- | --- | --- |
| Regular studio | `.\start-overtone.bat -Port 8766` | `./start-overtone.sh --port 8766` |
| Offline with existing build and models | `.\start-overtone.bat -Offline -Port 8766` | `./start-overtone.sh --offline --port 8766` |
| English transcription | `.\start-overtone.bat -WithCaptions -Port 8766` | `./start-overtone.sh --with-captions --port 8766` |
| Karaoke with pretrained separation and English lyrics | `.\start-overtone.bat -WithOnnx -WithCaptions -Port 8766` | `./start-overtone.sh --with-onnx --with-captions --port 8766` |
| Recompile native changes | `.\start-overtone.bat -BuildFromSource -Port 8766` | `./start-overtone.sh --build-from-source --port 8766` |

**After updating the repo**, rebuild the web app too. The launchers reuse
an existing `web/dist`. Run `npm --prefix web ci` if dependencies are missing or
the lockfile changed, then `npm --prefix web run build`. Restart and refresh.
If the new tabs are missing, check that you opened the server URL printed
by the terminal and that `web/dist/index.html` exists.

**Choose audio settings** in the sliders menu before uploading, or select
**Analyze** to process the current track again. Export lyrics and edits first.

| Use | Separator | Note transcriber |
| --- | --- | --- |
| Start quickly without model downloads | HPSS | Polyphonic for chords or YIN for one melody |
| Practice vocals, piano or guitar | ONNX (HTDemucs) | ONNX (Basic Pitch) or Polyphonic |
| Use the retrained compact models offline | U-Net | CQT CNN |

If the ONNX choices are unavailable, check the engine badge and the ONNX
setup section below. The six-part model adds separate guitar and piano when
available. A four-part result groups other instruments into **Other**.
Whisper turns words into captions. The note transcriber estimates pitches.

Try HTDemucs for six parts. Piano and guitar can bleed into Other,
especially in dense mixes. For the retrained models, choose **U-Net** and
**CQT CNN** in Settings and run **Analyze**. The CNN covers MIDI 48–83.
For low bass or high piano, try Basic Pitch or Polyphonic. See the
[benchmark results and commands](ml/benchmarks/README.md) for comparisons.

If DirectML reports a device error, start the existing build on CPU in
PowerShell. This keeps the ONNX weights and avoids GPU retries.

```powershell
$env:OVERTONE_ONNX_DEVICE = "cpu"
.\start-overtone.bat -Offline -Port 8766
```

After stopping the server, use `Remove-Item Env:OVERTONE_ONNX_DEVICE` in
that shell to restore automatic selection.

Studio summarizes repeated ONNX startup warnings about device placement,
Sin/Cos optimization and ScatterND once per process. Errors and provider
fallbacks remain visible. For the original warnings, set
`$env:OVERTONE_ONNX_LOG = "full"` before launching Studio. Use
`Remove-Item Env:OVERTONE_ONNX_LOG` to restore concise output on the next run.

For direct server control on a Windows Visual Studio build, substitute your
binary path if needed. The first example starts with a file. The second uses
the multilingual model after you cache it as described in [Local track captions](#local-track-captions).

```powershell
.\build-studio\cli\Release\overtone.exe serve "C:\Music\song.wav" --port 8766 --sep hpss --transcribe poly --no-ytdlp
.\build-studio\cli\Release\overtone.exe serve --port 8766 --caption-python .\.venv\Scripts\python.exe --caption-model small --sep onnx --transcribe onnx
```

### Local model comparisons

For the locally trained 88-key model, keep the calibration JSON beside the
ONNX file. With the Windows release built in `build/cli`, run this from the
repository root. Training outputs under `out/` are local and excluded from Git.

```powershell
.\build\cli\overtone.exe serve --port 8766 --transcribe onnx --transcribe-model out/quality-v8/transcriber_multi_v8.onnx
```

The eight-epoch fine-tune started from v7. With
`--select-metric macro-f1`, checkpoint selection pools counts within each
validation dataset and gives each dataset and each task equal weight.
Epoch six scored highest. The following CPU comparisons hold the decoder
fixed and use each model's own calibration. Frame F1 measures which pitches
sound at each 20 ms step. Onset F1 matches same-pitch attacks within 50 ms.
The benchmark scores MIDI pitches 28 through 88.

| Held-out set | Clips | Frame F1, v7 → v8 | Onset F1, v7 → v8 |
| --- | ---: | ---: | ---: |
| GuitarSet | 60 | 0.826 → 0.827 | 0.822 → 0.830 |
| MAESTRO | 10 | 0.420 → 0.434 | 0.589 → 0.635 |
| Slakh | 20 | 0.589 → 0.618 | 0.451 → 0.474 |
| MusicNet | 4 | 0.538 → 0.555 | 0.372 → 0.387 |

Separately, on the same 60 GuitarSet clips, the updated polyphonic, YIN,
CQT CNN and Basic Pitch backends improved onset F1 from 0.189 to 0.532,
0.354 to 0.377, 0.488 to 0.569 and 0.783 to 0.784 respectively.
Tempo estimates within 4% rose from 36 to 40 clips. These results cover
one held-out guitarist. The small subsets above cannot establish accuracy
across all recordings.

On 50 held-out 15-second MUSDB18-HQ excerpts, mean stem SDR rose from
0.27 to 1.06 dB for HPSS and 0.50 to 0.79 dB for the synthetic U-Net.
Higher SDR means less distortion. The separate ten-epoch four-stem
experiment (`out/quality-v8/separator_musdb_v8.onnx`) improved mean SDR
from −0.04 to 0.13 dB over v6. Drum SDR gained 0.88 dB, but bass lost
0.22 dB and silent-stem leakage increased from −35.09 to −33.61 dBFS.
It remains experimental. Both custom models require explicit selection.

## Module Overview

| Module | Library Target | What Is Built |
| --- | --- | --- |
| `core/` | `ovt_core` | Hardened PCM8/16/24/32 & float32 WAV I/O, magic-byte `AudioDecoder` with safe no-shell `ffmpeg` fallback (MP3/FLAC/OGG/M4A), lock-free SPSC `AudioRingBuffer` & streaming frame sources, cached `FftPlan` + real-FFT, polyphase sinc resampling, COLA-normalized STFT/ISTFT, spectral flux, pitch utilities, additive synth, test harness. |
| `modules/spectral/` | `ovt_spectral` | Octave-decimated CQT, harmonic CQT, parabolic & phase-vocoder peak refinement, cents error helper, and global tuning offset estimation. |
| `modules/ml/` | `ovt_ml` | Contiguous NCHW `Tensor`, `Linear`, `Conv2d` (vectorized interior SAXPY), `MaxPool2d2x2`, `Upsample2dNearest` (exact 2× fast path), inference-only `ForwardInference`/`ForwardInPlace`, losses, AdamW optimizer, and `OVTMLW01` checkpoint I/O. |
| `modules/recognition/` | `ovt_recognition` | Avery Wang (2003) constellation peak picking with DC removal, log-band selection, adaptive local thresholding, spread target-zone pairing, `dt±1` neighbor matching, IDF weighting, smoothed centroid offset voting, and `OVTFPDB1` v1/v2 binary persistence. |
| `modules/separation/` | `ovt_separation` | Two-pass sliding-window median HPSS with Wiener soft masks (low-RAM single-stem-at-a-time synthesis), stereo mid/side vocal weighting, configurable `mono_vocal_weight`, `SeparateWithDiagnostics`, plus optional ONNX Runtime overlap-add stereo separator (`-DOVERTONE_USE_ONNXRUNTIME=ON`). |
| `modules/unet_separator/` | `ovt_unet_separator` | Compact 7,220-parameter pure C++20 2D spectral U-Net (`models/unet_synth.ovtmlw`, 29.3 KB; synthetic validation mean SDR `8.57 dB`). |
| `modules/transcription/` | `ovt_transcription` | Spectral-flux onset detector (robust upper-percentile normalization), FFT-accelerated YIN pitch tracker (running median, bend pruning), cached-template harmonic-salience polyphonic transcriber, Basic Pitch 3-head C++ decoder (1-frame dropout bridging, sliding 43,844-sample ONNX windows), and atomic SMF Format 0 MIDI writer with refcounted pitch bends. |
| `modules/cnn_transcriber/` | `ovt_cnn_transcriber` | Compact 13,390-parameter pure C++20 3-channel CQT pitch & onset CNN (`models/cqt_cnn_synth.ovtmlw`, 54.0 KB; synthetic validation frame F1 `0.965`, note-onset F1 `0.967`). |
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
overtone serve [song.wav] [--host 127.0.0.1] [--port 8765] [--no-open] [--no-ytdlp] [--caption-python path] [--caption-model tiny.en|small|path] [--sep hpss|unet|onnx] [--transcribe yin|poly|cnn|onnx]
overtone demo out\demo
```

### Interactive Studio Web UI (`overtone serve`)

On **Home**, upload or drop audio, use **Paste link** to open a URL or search
by title, or choose **Live input** to record. Use **Library** for analyzed
tracks and saved Spotify links. Press **Ctrl+K** (**Command+K** on Mac) to
find a tool or track from any screen. Browser Back and Forward switch views
without reloading the audio. The sun or moon button switches themes. The
studio starts in dark mode and remembers your choice in this browser.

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
- **How it works** includes six 48-second animated videos. Press **Play**
  to hear synthetic examples that follow the pictures. Each video has captions,
  four chapter buttons, playback speed, mute and fullscreen controls. With
  reduced motion enabled, the pictures change once per caption.
  **Challenge** gives you three rounds per topic. Mix the parts, match a
  pitch, mute the drum hits, find a guitar fret, train a simple model and
  line up two audio fingerprints. Use **Free play** for open-ended experiments.
  Both modes work independently of the video and your track. Compare speed
  and vocal removal using the [recorded benchmark results](ml/benchmarks/README.md).
- **Karaoke** scrolls timed lyrics as you mix the backing parts. Use a
  speaker button to mute a part or **Solo** to isolate it. Choose **Solo**
  again to return to your previous mix.

Use the player in any view to seek on the waveform, adjust speed, loop a
section or toggle **CC**. The analysis, edits and captions follow local playback.

### Editing the lesson videos

Studio loads one local WebM at a time from `web/public/lessons`. Normal web
builds copy the finished files. Playing them requires no rendering tools.

To change a movie, edit the scenes and cues in `web/src/lesson*.ts` and the
matching signal examples in `web/scripts/lesson-audio.mjs`. With Node 24,
Playwright Chromium and FFmpeg with VP9 and Opus support installed, run
`npm --prefix web run render:lessons -- tour` and rebuild Studio. Omit
`tour` to regenerate all six, or use another lesson ID. The script accepts
`PLAYWRIGHT_CORE_PATH` and `FFMPEG` for custom installations. Use
`--mix-only` to refresh sound or captions from an existing silent render
in `out/lesson-films`.

### Spotify links

1. On Home or under **Add audio**, paste an `open.spotify.com` track, album,
   playlist or episode link or a `spotify:track:...` URI and select **Add to library**.
   The studio opens shared links directly in the browser without waiting for
   the local import server. It removes sharing parameters before opening.
2. Use the [official Spotify player](https://developer.spotify.com/documentation/embeds)
   or **Open in Spotify** to listen. Availability and preview length depend on
   Spotify. An internet connection is required for the player.
3. Choose **Load matching audio** and select your recording, or **Pair with
   current track** if you already analyzed that recording. **Pair from library**
   lets you choose another unpaired track in this session. A playlist link
   opens the collection in Spotify and does not import every song.
4. To reuse a file across restarts, check **Keep a copy** before choosing it.
   In **Library**, reopen the link and choose **Open analyzed track** during
   the session or **Analyze saved audio** after restarting. Saved copies use
   browser storage and may be evicted. Use **Forget saved audio** to keep just
   the link, or **Remove** to delete both. Neither changes the original file.

Spotify controls its own playback. Overtone does not download, analyze,
transcribe or synchronize with the Spotify stream. Use the local player for
visualizations and timed lyrics. Links are saved in the current browser profile
for the same host and port. Analysis and captions live in server memory.
Export lyrics before stopping the server.

### Score and playback

Open **Score & tab** and select a note to reveal the editor. Long arrangements
render in groups of four measures. If engraving fails, a compact view keeps
the notes visible. When practicing, open **Playback** and try **Felt** for
softer piano attacks, **Grand** for clearer attacks or **Electric** for a
different tone. Compare **Staccato** with **Sustained** on the same passage.
**Auto** uses estimated note timing and dynamics. These synthesized previews
approximate articulation and do not identify a recording's exact instrument
or pedal movements. MIDI files use instrument programs where available.
The receiving player's sound bank determines how they sound.

### Sing along

1. Load audio, then open **Karaoke → Add lyrics**. In Captions, use **Import
   lyrics** for timed LRC, **Edit / Align** for pasted lyrics, or **Transcribe
   track** for local Whisper. Plain lyrics need timing. Review automatic
   alignment before singing. Export an LRC file to reuse the timings.
2. Return to **Karaoke**, press **Play**, and select any line to jump there.
   Try **No vocals**, **Vocals only**, or **Original**. Tap a part to mute or
   restore it. **Solo** isolates one part. Drag the sliders to set the mix.
3. The player streams eight-second windows for audible parts. It pauses if
   a part fails to load. Check the connection to the local server and retry.
   Separation is approximate. Use 1× speed to preserve pitch in a custom mix.
   Leaving Karaoke returns playback to the original mix.

### Local track captions

New imports start captioning automatically by default. In Settings you can
turn off automatic captions or just disable automatic LRCLIB searches.
For public music links and paired Spotify tracks, Overtone looks for timed
lyrics using song metadata and track length. If no close match is available,
it tries YouTube subtitles for YouTube imports, then local Whisper when
configured. With **Vocals only** selected it can retry with the full mix.
Ordinary local uploads skip automatic online lookup. No audio goes to LRCLIB.

For a local recording, open **Captions → Lyrics sources, timing & export**
and enter the artist and song title to search [LRCLIB](https://lrclib.net/)
manually. This sends the search metadata online. Check alternate versions
and repeated choruses before exporting. If the timing differs, import a
matching LRC or edit the lines. Export before restarting the server.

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

In **Captions → Lyrics sources, timing & export**, choose the mix or vocals and language, then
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
  local files to WAV with browser codecs, preserving stereo when available.
- **Live input** supports microphone and tab audio through Web Audio. Enable
  `OVERTONE_USE_MINIAUDIO` for native microphone and Windows WASAPI loopback.
- Song names return search links. Importing supported videos requires
  permission, confirmation in the UI, `yt-dlp` and `ffmpeg`. Use `--no-ytdlp`
  to disable that importer.

## Documentation

- [docs/PLAN.md](docs/PLAN.md) — Roadmap, completed milestones, and future work.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Shared types, module boundaries, CMake options, and Google C++ Style Guide conventions.
- [docs/research/README.md](docs/research/README.md) — Literature references and parameter specifications.

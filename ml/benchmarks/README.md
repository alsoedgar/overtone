# Overtone Benchmark Harness

`ml/benchmarks/eval_overtone.py` evaluates either `overtone.exe` CLI runs or
precomputed stem WAVs, MIDI, and MusicXML predictions using only the Python
standard library and `numpy`. Optional `soundfile` and `mido` packages are used
automatically when installed; otherwise PCM WAV (`wave`) and SMF Format 0/1
MIDI fallbacks are used.

## Metrics

- **Separation** (`vocals`, `bass`, `drums`, `other`):
  - Classic SDR (dB) and zero-mean scale-invariant SI-SDR (dB) per stem.
  - Unweighted mean SDR and mean SI-SDR across non-silent reference stems.
- **Transcription** (default MIDI 28–88; pass `--midi-range full` for 0–127):
  - Frame-level precision/recall/F1 (default `--frame-hop-ms 20`).
  - Note-onset precision/recall/F1 (default `--onset-tol-ms 50`, exact pitch,
    1-to-1 optimal sorted matching).
- **Rhythm & Harmony**:
  - Absolute BPM error, exact hit (±4%), and octave-tolerant hit (±4% of
    `0.5x`, `1x`, or `2x`).
  - Key exact match and relative major/minor match (e.g., `C major` ↔ `A minor`).
- **Performance**:
  - Wall-clock elapsed seconds and RTF (`elapsed_sec / audio_duration_sec`).

## Remix accuracy

The report compares aligned stems at three vocal levels. Higher SDR means
a closer waveform match. Full volume measures reconstruction. It cannot
tell you whether individual parts sound clean. With four references and
six predictions, guitar and piano count toward Other.

These Windows Release runs use identical inputs before and after the changes.
Seven clips use harmonic melodies with vibrato as vocal proxies. The eighth
uses independent Microsoft Zira speech. There is no recorded singing.
Each entry is the mean of eight clip scores in dB. ONNX ran on CPU.

| Separator | Muted vocals, before → after | Half vocals, before → after | Mean stem SDR, before → after |
| --- | ---: | ---: | ---: |
| HPSS | 1.88 → 2.46 | 8.86 → 9.62 | 0.62 → 1.73 |
| U-Net | 3.02 → 3.95 | 9.94 → 11.11 | 1.74 → 2.66 |
| HTDemucs six-stem | 2.29 → 0.72 | 7.27 → 7.88 | 5.54 → 5.08 |

The six-stem path keeps unassigned sound in Other. It preserves the full
mix more closely (15.05 → 76.22 dB), but retains more synthetic lead when
HTDemucs misses it. Muted-vocal SDR improved for speech over accompaniment
(12.11 → 13.85 dB), including a second speech clip checked separately
(10.24 → 14.76 dB). The HTDemucs weights are unchanged. Test with actual
vocal multitracks before drawing conclusions about singing.

The compact CNN was evaluated on 12 independently rendered clips with 192
notes. Frame F1 went from 0.925 to 0.967, and after the v6 retraining with
soft onsets, cosine LR, and richer harmonic/vibrato/EQ/reverb augmentation,
reached **0.974** (192 matches, two extra detections; onset F1 0.995). Basic
Pitch scored 0.877 note-start F1 on the same short synthetic lines.

## Real External Dataset Benchmarks (v6, RTX 5080 CUDA 13)

### MUSDB18-HQ Test Split (16 tracks, 15s excerpts)

Evaluated with `eval_overtone.py` (including per-stem `mute_*`/`half_*` remix
SDR and silent-stem leakage). All ONNX models are MIT-licensed.

| Configuration | Vocals | Bass | Drums | Other | Mean SDR | Mean SI-SDR | Mute Vocals | Half Vocals | Mute Bass | Silent Leak | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HPSS baseline | -1.17 | -6.96 | -0.64 | 1.30 | -1.79 | -6.99 | 9.83 | 16.19 | 4.75 | -36.03 | 0.017 |
| HPSS + `--include-vocal-sibilance` | -1.24 | -6.96 | -0.64 | 1.33 | -1.80 | -6.94 | 9.74 | 16.10 | 4.75 | -35.87 | 0.021 |
| U-Net (`unet_synth` before v6) | -0.98 | -6.37 | 0.28 | 1.16 | -1.40 | -5.86 | 9.74 | 16.10 | 5.34 | -34.04 | 0.024 |
| U-Net v6 (promoted) | -1.20 | -5.47 | 0.68 | 1.31 | -1.04 | -5.32 | 9.37 | 15.73 | 6.24 | -32.61 | 0.031 |
| Custom `separator_musdb_v6.onnx` (85 tracks, 25 ep) | -2.03 | -3.75 | -1.44 | -0.38 | -1.81 | -6.99 | 9.08 | 15.44 | 7.96 | -36.10 | 0.066 |
| HTDemucs 6-stem (`htdemucs_6s_conv.onnx`) | 10.09 | 1.94 | 10.08 | 7.59 | 7.42 | 5.31 | 25.24 | 31.46 | 13.65 | -80.82 | 0.183 |
| HTDemucs-ft (`htdemucs_ft_conv.onnx`) | 7.94 | 4.28 | 10.32 | 7.25 | 7.47 | 5.94 | 23.16 | 29.42 | 15.99 | -79.10 | 0.490 |
| HTDemucs-6s + Mel-Band RoFormer | **13.59** | 1.94 | 10.08 | **8.27** | 8.36 | 6.27 | 29.84 | 35.41 | 13.65 | **-108.81** | 0.420 |
| HTDemucs-6s + RoFormer + `shifts=1, overlap=0.5` | **13.59** | 1.95 | 10.04 | **8.31** | 8.36 | 6.41 | 29.28 | 35.09 | 13.66 | -101.89 | 0.396 |
| **HTDemucs-ft + Mel-Band RoFormer** | **13.59** | **4.28** | **10.32** | 8.10 | **8.92** | **7.42** | **30.08** | **35.70** | **15.99** | **-108.81** | 0.892 |
| HTDemucs-6s + RoFormer + `--raw-other` | 13.59 | 1.88 | 10.06 | 7.00 | 8.01 | 5.78 | 16.61 | 18.02 | 11.65 | -108.81 | 0.373 |

Use `--vocal-model models/onnx/melband_roformer_vocals_fp16_fused.onnx` with
`--backend onnx` to combine Mel-Band RoFormer vocal removal (2-stem
`tensor(float16)` output) with HTDemucs-6s (6-stem guitar/piano) or
HTDemucs-ft (4-stem specialist bag). Keep mixture consistency enabled (omit
`--raw-other`): disabling it dropped `mute_vocals` from `29.84` to `16.61 dB`.

### GuitarSet Test Split (Player 5, 60 tracks, player-disjoint)

Split strictly by player: Players 0–3 train (480 pairs: mic + pickup_mix),
Player 4 validation (120 pairs), Player 5 test (60 mic tracks).

| Model | Frame P | Frame R | Frame F1 | Onset P | Onset R | Onset F1 | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Poly (`polyphonic_transcriber`) | 0.579 | 0.607 | 0.593 | 0.192 | 0.187 | 0.189 | 0.012 |
| CQT-CNN (`cqt_cnn_synth` before v6) | 0.812 | 0.276 | 0.412 | 0.777 | 0.316 | 0.449 | 0.017 |
| CQT-CNN v6 (promoted) | 0.802 | 0.293 | 0.430 | 0.754 | 0.361 | 0.488 | 0.018 |
| Spotify Basic Pitch (`basic_pitch_nmp.onnx`) | 0.804 | 0.833 | 0.818 | 0.716 | 0.863 | 0.783 | 0.036 |
| `transcriber_guitarset_v6.onnx` (default 0.50/0.30) | 0.746 | **0.905** | 0.818 | 0.744 | **0.894** | 0.812 | 0.038 |
| **`transcriber_guitarset_v6.onnx` (calibrated 0.65/0.70)** | **0.854** | 0.825 | **0.839** | **0.839** | 0.847 | **0.843** | 0.038 |

`OnnxBasicPitchTranscriber` automatically loads matching
`<model_path>.calibration.json` sidecar thresholds (`note_thresh`,
`onset_thresh`) emitted by `train_transcriber_onnx.py`.

## Real External Dataset Benchmarks (v7, RTX 5080 CUDA 13)

### Full 50-Track Official MUSDB18-HQ Test Split

| Configuration | Vocals | Bass | Drums | Other | Mean SDR | Mean SI-SDR | Mute Vocals | Half Vocals | Mute Bass | Mute Drums | Mute Other | Silent Leak | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HTDemucs 6-stem (`htdemucs_6s_conv.onnx`) | 10.49 | 6.92 | 10.74 | 6.75 | 8.77 | 7.58 | 19.41 | 25.77 | 16.99 | 14.83 | 12.94 | -70.34 | 0.244 |
| HTDemucs-6s + Mel-Band RoFormer | **14.30** | 6.92 | 10.74 | 7.33 | 9.85 | 8.75 | 24.40 | 30.43 | 16.99 | 14.83 | 13.52 | -91.30 | 0.324 |
| **HTDemucs-ft + Mel-Band RoFormer** | **14.30** | **8.40** | **11.27** | **7.54** | **10.39** | **9.56** | **24.52** | **30.56** | **18.80** | **15.36** | **13.73** | **-94.75** | 1.475 |

### 3-Model Hybrid Ensemble & Soft Bleed Gate (16-track MUSDB18-HQ)

| Configuration | Vocals | Bass | Drums | Other | Mean SDR | Mean SI-SDR | Mute Vocals | Half Vocals | Full Mix | Silent Leak | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3-model hybrid (`6s` guitar/piano + `ft` bass/drums + RoFormer vocals) | **13.59** | **4.28** | **10.32** | **8.10** | **8.92** | 7.42 | 29.84 | 35.41 | 74.06 | -108.81 | 1.560 |
| `ft` + RoFormer + `--soft-bleed-gate --bleed-gate-db -55` | 13.57 | 4.13 | 10.11 | 8.02 | 8.80 | 8.19 | **30.33** | **35.86** | **76.54** | **-120.00** | 0.633 |
| **`ft` + RoFormer + `--soft-bleed-gate --bleed-gate-db -65`** | 13.58 | 4.18 | 10.29 | **8.10** | 8.88 | **8.26** | 30.30 | 35.85 | 76.41 | -113.58 | **0.596** |

`--soft-bleed-gate` applies a smooth 20 ms centered RMS 2.5:1 soft-knee
expander (leaving active audio ≥ `gate_db` bit-identical) and reassigns exact
residual into `other`.

### Multi-Instrument Transcription (Duration-Trimmed Held-Out Test Splits)

`transcriber_multi_v7.onnx` was warm-started from
`transcriber_guitarset_v6.pt` and fine-tuned across **778 real pairs**
(`guitarset=0.35`, `slakh2100=0.30`, `maestro=0.25`, `musicnet=0.10`; 16
epochs, warmup=2, `--multi-res-fft`, `--augment-fx`, `--amp`, calibrated
`note=0.70 / onset=0.60`).

| Test Set | Spotify `basic_pitch_nmp` (Frame / Onset F1, Onset P) | `guitar_v6` (guitar-only) | **`multi_v7` (fine-tuned)** | `multi_v7` vs Basic Pitch |
| --- | ---: | ---: | ---: | ---: |
| **GuitarSet** (60 acoustic guitar) | 0.818 / 0.783 (0.716) | **0.839 / 0.843** (0.839) | 0.826 / 0.822 (**0.843**) | **+0.008 / +0.039** (+0.127 P) |
| **Slakh2100** (20 full-band mixes) | 0.522 / 0.408 (0.453) | 0.546 / 0.409 (0.521) | **0.589 / 0.452** (**0.642**) | **+0.067 / +0.044** (+0.189 P) |
| **MAESTRO** (10 concert grand piano) | 0.496 / **0.712** (0.756) | 0.305 / 0.437 (0.720) | 0.420 / 0.589 (**0.812**) | +0.056 Onset P |
| **MusicNet** (4 strings/woodwinds) | **0.571 / 0.420** (0.450) | 0.390 / 0.243 (0.432) | 0.538 / 0.372 (**0.479**) | +0.029 Onset P |

### Run the comparison

Use Python with NumPy and set the executable path for your build. Omit
`--voice` for eight synthetic clips, or provide a clean PCM WAV to replace
only the final lead. Reuse the same manifest for both builds and keep a
separate copy of the old weights.

```powershell
$exe = ".\build-msvc\cli\Release\overtone.exe"
python ml/benchmarks/stereo_mask.py --test-dir out/remix --voice voice.wav
python ml/benchmarks/eval_overtone.py --manifest out/remix/manifest.json --overtone-bin $exe --subcommand separate --out-json out/unet.json -- --backend unet --model modules/unet_separator/models/unet_synth.ovtmlw
python ml/benchmarks/pitch_fixtures.py out/phrases
python ml/benchmarks/eval_overtone.py --manifest out/phrases/manifest.json --overtone-bin $exe --subcommand transcribe --out-json out/pitch.json -- --backend cnn --model modules/cnn_transcriber/models/cqt_cnn_synth.ovtmlw
```

The stereo calibration fits one mask coefficient on 64 generated pairs and
validates on 16 separate clips. It prints the result without editing source.
Use `--data-root PATH` to fit on aligned stereo files under `train/` instead.
The test set is separate from training and coefficient selection.

For an independent music benchmark, review the
[MUSDB18 terms](https://sigsep.github.io/datasets/musdb.html) before
downloading the noncommercial seven-second excerpts. Keep the official
test split out of model selection.

```powershell
python ml/training/download_musdb_7s.py --raw-dir out/musdb --download --extract --split test --write-manifest out/musdb/test.json
python ml/benchmarks/eval_overtone.py --manifest out/musdb/test.json --overtone-bin $exe --subcommand separate --out-json out/musdb/results.json -- --backend onnx --model models/onnx/htdemucs_6s_fp16weights.onnx
```

## Quick Self-Test

Synthesizes a deterministic temporary fixture and verifies all metric paths
with zero external datasets:

```bash
python ml/benchmarks/eval_overtone.py --self-test
```

## Manifest JSON Format

Paths are resolved relative to the manifest file directory unless absolute.

### Precomputed Mode

```json
{
  "clips": [
    {
      "id": "track_01",
      "audio": "audio/track_01.wav",
      "ref_stems": {
        "vocals": "ref/track_01/vocals.wav",
        "bass": "ref/track_01/bass.wav",
        "drums": "ref/track_01/drums.wav",
        "other": "ref/track_01/other.wav"
      },
      "pred_stems": {
        "vocals": "pred/track_01/vocals.wav",
        "bass": "pred/track_01/bass.wav",
        "drums": "pred/track_01/drums.wav",
        "other": "pred/track_01/other.wav"
      },
      "ref_midi": "ref/track_01.mid",
      "pred_midi": "pred/track_01.mid",
      "ref_bpm": 120.0,
      "pred_bpm": 119.5,
      "ref_key": "C major",
      "pred_key": "A minor",
      "elapsed_sec": 0.42
    }
  ]
}
```

### CLI Mode (`overtone.exe`)

Provide `--overtone-bin` and `--subcommand` (`pipeline`, `separate`,
`transcribe`, or `score`). Omit `pred_*` fields; the harness invokes the binary,
measures wall-clock time, parses `Tempo:` / `bpm=` / `Key:` from stdout, and
evaluates the generated outputs.

Optional per-clip fields:
- `subcommand`: overrides `--subcommand`.
- `extra_args`: list of extra CLI flags (appended after any `--extra-arg=...` or trailing `-- ...` flags).
- `pred_midi_stem`: for `pipeline`, chooses `"other"` (default), `"vocals"`,
  `"bass"`, or `"score"` (`score.musicxml`).

## Benchmarking Real Datasets

### GuitarSet Excerpts

1. Download/extract (opt-in, CC-BY-4.0, Zenodo record `3371780`; ~696 MB for
   `annotation.zip` + `audio_mono-mic.zip`) and generate a manifest:

```bash
python ml/training/prepare_guitarset.py \
  --raw-dir data/guitarset_raw \
  --out-dir data/guitarset_pairs \
  --download --extract \
  --limit 20 \
  --write-manifest data/guitarset_pairs/manifest.json
```

2. Run `overtone.exe transcribe` (or `score` / `pipeline`):

```bash
python ml/benchmarks/eval_overtone.py \
  --manifest data/guitarset_pairs/manifest.json \
  --overtone-bin build/cli/overtone.exe \
  --subcommand transcribe \
  --out-json out/bench_guitarset.json \
  --out-md out/bench_guitarset.md \
  -- --backend poly
```

### MUSDB18-HQ Excerpts

Create a manifest referencing `mixture.wav` and the four ground-truth stem WAVs
(`vocals.wav`, `bass.wav`, `drums.wav`, `other.wav`) under each excerpt folder:

```json
{
  "clips": [
    {
      "id": "musdb_excerpt_01",
      "audio": "/path/to/musdb18hq/test/Track01/mixture.wav",
      "ref_stems": {
        "vocals": "/path/to/musdb18hq/test/Track01/vocals.wav",
        "bass": "/path/to/musdb18hq/test/Track01/bass.wav",
        "drums": "/path/to/musdb18hq/test/Track01/drums.wav",
        "other": "/path/to/musdb18hq/test/Track01/other.wav"
      }
    }
  ]
}
```

Then run:

```bash
python ml/benchmarks/eval_overtone.py \
  --manifest data/musdb_manifest.json \
  --overtone-bin build/cli/overtone.exe \
  --subcommand separate \
  --out-json out/bench_musdb_hpss.json \
  --out-md out/bench_musdb_hpss.md \
  -- --backend hpss
```

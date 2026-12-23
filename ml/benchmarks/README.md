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
notes. Frame F1 went from 0.925 to 0.967. Note-start F1 went from 0.951
to 0.995 (192 matches, two extra detections). Basic Pitch scored 0.877
note-start F1 on the same short synthetic lines, intervals and triads
within the compact model's range.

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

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

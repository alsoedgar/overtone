# Offline Real-World ML Training & ONNX Export

Overtone keeps pure C++20 zero-dependency models (`*.ovtmlw`) for offline
demos and baseline testing, while competitive separation and transcription
models are trained offline with PyTorch and exported to ONNX for C++ inference
via `-DOVERTONE_USE_ONNXRUNTIME=ON`.

Use `--backend onnx --model PATH` with `separate` or `transcribe` in an ONNX
build. The native [U-Net](../../modules/unet_separator/README.md) and
[pitch CNN](../../modules/cnn_transcriber/README.md) trainers need no Python
packages.

## Setup (Windows PowerShell)

Requires Python 3.10–3.13 (`torch>=2.5` / `torchaudio>=2.5` for Python 3.13
Windows support).

```powershell
python -m venv .venv
.venv\Scripts\pip install -r ml\training\requirements.txt
```

## Pretrained Zero-Training Weights (`fetch_pretrained_onnx.py`)

For immediate ONNX Runtime inference without local training, fetch permissively
licensed open-weights checkpoints:

- `basic_pitch`: Spotify Basic Pitch `nmp.onnx` (Apache-2.0, ~230 KB)
- `htdemucs_4s_fp16`: HTDemucs 4-stem fp16-weights ONNX (MIT, ~166 MB)
- `htdemucs_6s_fp16`: HTDemucs 6-stem fp16-weights ONNX (MIT, ~136 MB)

```powershell
.venv\Scripts\python ml\training\fetch_pretrained_onnx.py --model basic_pitch --out-dir models\onnx
.venv\Scripts\python ml\training\fetch_pretrained_onnx.py --model htdemucs_4s_fp16 --out-dir models\onnx
.venv\Scripts\python ml\training\fetch_pretrained_onnx.py --model htdemucs_6s_fp16 --out-dir models\onnx
```

## Datasets & License Notes

Check dataset licensing and redistribution terms before use:

- **GuitarSet** ([Zenodo 3371780](https://zenodo.org/records/3371780), DOI
  `10.5281/zenodo.3371780`): **CC-BY 4.0** (attribution required). Total ~8.2 GB;
  default `annotation.zip` + `audio_mono-mic.zip` subset is ~696 MB.
- **MUSDB18-7-WAV**: **Non-commercial research and educational use only**.
- **MAESTRO**: **CC-BY-NC-SA 4.0** (non-commercial, attribution, share-alike).

## Dataset Preparation (`prepare_guitarset.py`)

Downloads are strictly opt-in (`--download`). Converts JAMS `note_midi`
annotations into `<track>.wav` + `<track>.mid` pairs without requiring the
`jams` package (uses `mido` if installed, else a pure-Python SMF Format 0
writer).

```powershell
.venv\Scripts\python ml\training\prepare_guitarset.py --raw-dir data\guitarset_raw --out-dir data\guitarset_pairs --download --extract --write-manifest data\guitarset_pairs\manifest.json
```

## 4-Stem / 6-Stem Separator (`train_separator_onnx.py`)

Trains an opset-17-safe dual-branch separator (time-domain `Conv1d` /
`ConvTranspose1d` encoder-decoder + real/imag spectral mask encoder fused via
cross-domain attention and a masked waveform head with zero complex ops and no
static `F.interpolate` sizes).

Supports MUSDB18-HQ, MUSDB18-7-WAV, or any folder layout:
`<data_root>/{train,test}/<track>/{mixture,drums,bass,other,vocals[,guitar,piano]}.wav`
(or flat `<data_root>/<track>/...`). Use `--stems 4` for
[MUSDB18](https://sigsep.github.io/datasets/musdb.html). Guitar and piano
can be part of `other` in these tracks. A six-stem recording needs distinct
targets, with both instruments excluded from `other`. Only use
`--allow-missing-stems` when a missing guitar or piano file means that part
is genuinely silent. The loader fills those missing parts with zeros.

### Training and validation

Both trainers use `train/` and optionally `val/`, `valid/` or `validation/`.
Without a validation folder, a seeded split holds out 15% of training tracks
when possible. Reserve the official `test/` folder for final evaluation.
Pass the dataset root containing `train/`, and give each recording a distinct
name across splits. Keep all versions of one performance together.

By default, `--crops-per-track 4` samples four regions of each training
track per epoch. Use `--crops-per-track 1` for a quicker iteration.
`--val-crops 3` checks up to three evenly spaced segments per held-out
recording. The loaders seek directly to those windows and use the same
windowed sinc filter as C++ when resampling. Run preprocessing tests with
`python -m unittest ml.training.test_training_audio` from the project root.

The separator remixes 75% of batches by default. These batches vary levels,
polarity and stereo orientation, sometimes combine sources from different
tracks, and sometimes mute one active source, including vocals. The summed
targets form the input. This draws on the
[Demucs augmentation recipe, section 5.3](https://arxiv.org/pdf/1911.13254).
Set `--remix-probability 0` to compare against the original recordings with
the same split, seed and epoch count.

The best checkpoint maximizes validation SDR averaged equally across active
stem types. The log reports the per-stem scores and, when silent targets are
available, leakage in dBFS. Lower leakage and higher SDR are desirable.
Use a fresh output name for a new split or experiment. Compare exported
candidates on independent tracks before changing the active model. The
synthetic smoke commands only check training and export mechanics.

```powershell
# 4-stem (matches OnnxDemucsSeparator default [drums, bass, other, vocals])
.venv\Scripts\python ml\training\train_separator_onnx.py --data-root C:\data\musdb18hq --stems 4 --out-onnx out\separator_4s.onnx --epochs 40 --batch-size 4 --sample-rate 44100 --segment-samples 343980

# 6-stem ([drums, bass, other, vocals, guitar, piano])
.venv\Scripts\python ml\training\train_separator_onnx.py --data-root C:\data\stems6 --stems 6 --out-onnx out\separator_6s.onnx --epochs 40 --batch-size 4 --sample-rate 44100 --segment-samples 343980

# Fast self-contained smoke test (no dataset required)
.venv\Scripts\python ml\training\train_separator_onnx.py --synthetic-smoke --stems 4 --out-onnx out\smoke_sep.onnx --epochs 1 --batch-size 2
```

### Separator Tensor Contract

Matches `OnnxDemucsSeparator` (`modules/separation/src/onnx_demucs_separator.cpp`)
exact externalized-STFT I/O signature:

| Property | Value |
| --- | --- |
| Sample rate | `44100 Hz` (`DemucsConfig::sample_rate`) |
| Inputs | `time [B, 2, segment_samples]` + `freq [B, 4, 2048, num_frames]` (`L_re, L_im, R_re, R_im`) |
| STFT | Externalized (`n_fft=4096`, `hop=1024`, periodic Hann, non-centered, Nyquist dropped) |
| Output | `stems [B, num_stems, 2, segment_samples]` |
| Stem order | 4-stem: `[drums, bass, other, vocals]`; 6-stem: `[drums, bass, other, vocals, guitar, piano]` |
| Dynamic axes | `batch`, `samples`, `frames` (verified via multi-length `onnxruntime` CPU checks) |

> Note: `OnnxDemucsSeparator` supports both 1-input waveform models
> (`[1, 2, T]`, e.g., `htdemucs_6s_fp16weights.onnx`) and 2-input
> external-STFT models (`time` + `freq`), with 4-stem or 6-stem output
> (6-stem keeps `guitar` and `piano` as separate stems on `StemSet`).

The output uses a [mixture consistency projection](https://arxiv.org/abs/1811.08521)
so the separated waveforms sum back to the input. Every separator export
checks the graph, ONNX Runtime output shape and finite values, agreement
with PyTorch, and mixture reconstruction at two input lengths.

## Polyphonic Transcriber (`train_transcriber_onnx.py`)

Trains a multi-head frame + onset + pitch-contour transcriber covering the full
88-key range **MIDI 21–108** by default (vocals, bass, guitar, and piano). Uses
a fixed Hann-windowed real/imag `Conv1d` DFT filterbank (`stride=256`, zero
complex ops), harmonic log-frequency projection, a frequency-preserving 2D CNN,
and residual dilated temporal `Conv2d` blocks. `AudioMidiDataset` samples random
`43844`-sample (~1.99 s at `22050 Hz`) crops across each full recording with
light gain jitter and optional additive noise augmentation. MIDI note-off
events are matched by channel and pitch. The labeler tracks
[CC64 sustain](https://midi.org/midi-1-0-control-change-messages) until
pedal release or the next attack of that note.

```powershell
# Full 88-key range (MIDI 21-108, matches BasicPitchConfig defaults)
.venv\Scripts\python ml\training\train_transcriber_onnx.py --data-root C:\data\guitarset_pairs --out-onnx out\transcriber_88key.onnx --epochs 30 --batch-size 8 --sample-rate 22050

# Fast self-contained smoke test (no dataset required)
.venv\Scripts\python ml\training\train_transcriber_onnx.py --synthetic-smoke --out-onnx out\smoke_tx.onnx --epochs 1 --batch-size 2
```

### Transcriber Tensor Contract

Matches `OnnxBasicPitchTranscriber` (`modules/transcription/include/overtone/transcription/basic_pitch_decoder.h`)
default `BasicPitchConfig` out of the box:

| Property | Value |
| --- | --- |
| Sample rate | `22050 Hz` mono |
| Input | `input_2 [B, 43844, 1]` |
| Output names | `note`, `onset`, `contour` (matched by substring in C++) |
| Frame count `T` | `172` (`padding=1024`, `hop=256`, `frame_rate_hz = 22050 / 256`) |
| Pitch range | MIDI 21–108 (`--midi-offset 21 --num-pitches 88 --contour-bins 3`) |
| Output shapes | `note [B, 172, 88]`, `onset [B, 172, 88]`, `contour [B, 172, 264]` |
| Training loss | Weighted `BCEWithLogitsLoss` (`--note-pos-weight`, `--onset-pos-weight`, `--contour-pos-weight`) |

Every export automatically runs `onnx.checker.check_model` and an `onnxruntime`
CPU inference check verifying input `[1, 43844, 1]`, exact output shapes,
finite values, and `[0, 1]` sigmoid bounds.

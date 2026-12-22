# Offline Real-World ML Training & ONNX Export

Overtone keeps pure C++20 zero-dependency models (`*.ovtmlw`) for offline
demos and baseline testing, while competitive separation and transcription
models are trained offline with PyTorch and exported to ONNX for C++ inference
via `-DOVERTONE_USE_ONNXRUNTIME=ON`.

> **CLI Note:** `cli/src/main.cpp` currently exposes `hpss`/`unet` separators
> and `yin`/`poly`/`cnn` transcribers (`*.ovtmlw`). `OnnxDemucsSeparator` and
> `OnnxBasicPitchTranscriber` are library backends in `ovt_separation` and
> `ovt_transcription`.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r ml/training/requirements.txt
```

## Dataset Preparation (`prepare_guitarset.py`)

Downloads are strictly opt-in (`--download`). GuitarSet
([Zenodo 3371780](https://zenodo.org/records/3371780), DOI
`10.5281/zenodo.3371780`, **CC-BY-4.0**) totals ~8.2 GB; the default
`annotation.zip` + `audio_mono-mic.zip` subset is ~696 MB.

```bash
python ml/training/prepare_guitarset.py \
  --raw-dir data/guitarset_raw \
  --out-dir data/guitarset_pairs \
  --download --extract \
  --write-manifest data/guitarset_pairs/manifest.json
```

Converts JAMS `note_midi` annotations into `<track>.wav` + `<track>.mid` pairs
without requiring the `jams` package (uses `mido` if installed, else a pure
Python SMF Format 0 writer).

## 4-Stem Separator (`train_separator_onnx.py`)

Trains a stereo magnitude-mask U-Net on paired stem folders (MUSDB18-HQ layout:
`<split>/<track>/{mixture,vocals,bass,drums,other}.wav`).

```bash
python ml/training/train_separator_onnx.py \
  --data-root /path/to/musdb18hq \
  --out-onnx out/separator_unet.onnx \
  --epochs 40 \
  --batch-size 8 \
  --sample-rate 16000
```

### Separator Tensor Contract Comparison

`train_separator_onnx.py` does **not** currently match the C++
`OnnxDemucsSeparator` (`modules/separation/src/onnx_demucs_separator.cpp`)
contract directly:

| Property | `train_separator_onnx.py` (`SpectralUNet4Stem`) | `OnnxDemucsSeparator` (HTDemucs via `demucs-onnx`) |
| --- | --- | --- |
| Sample rate | `16000 Hz` (default) | `44100 Hz` (`DemucsConfig::sample_rate`) |
| Inputs | 1 tensor: `mixture [1, 2, samples]` | 2 tensors: time `[1, 2, 343980]` + freq `[1, 4, 2048, num_frames]` (`L_re, L_im, R_re, R_im`) |
| STFT / ISTFT | Internal `torch.stft`/`torch.istft` (`n_fft=1024`, `hop=256`) | Externalized in C++ (`n_fft=4096`, `hop=1024`, Hann, Nyquist dropped) |
| Outputs | `stems [1, 4, 2, samples]` | `[1, 4, 2, T]` (stereo) or `[1, 4, T]` (mono) |
| Stem order | `[vocals, bass, drums, other]` | **`[drums, bass, other, vocals]`** (`vocals` and `drums` swapped) |

Known export caveats in `train_separator_onnx.py`:
- `torch.stft(..., return_complex=True)` and `torch.istft(...)` fail legacy
  TorchScript `torch.onnx.export(..., opset_version=17)`. For C++ HTDemucs
  inference, export via `demucs-onnx` (externalized STFT/ISTFT) instead.
- `F.interpolate(..., size=e2.shape[-2:])` freezes static spatial dimensions
  when traced with a fixed dummy tensor, which breaks dynamic `samples` lengths.
- Exported graphs are not automatically verified with `onnx` / `onnxruntime`.

## Polyphonic Transcriber (`train_transcriber_onnx.py`)

Trains a multi-head frame + onset + pitch-contour CNN covering **MIDI 28–88**
(low bass E1 through high guitar E6), accepting `<audio>.wav` + `<audio>.mid`
pairs (e.g., from `prepare_guitarset.py` or MAESTRO).

```bash
python ml/training/train_transcriber_onnx.py \
  --data-root /path/to/audio_midi_pairs \
  --out-onnx out/transcriber_midi28_88.onnx \
  --epochs 30 \
  --batch-size 8 \
  --sample-rate 22050
```

### Transcriber Tensor Contract Comparison

| Property | `train_transcriber_onnx.py` (`WideRangeTranscriber`) | `OnnxBasicPitchTranscriber` (default `BasicPitchConfig`) |
| --- | --- | --- |
| Sample rate | `22050 Hz` mono | `22050 Hz` mono |
| Input | `input_2 [1, 43844, 1]` | `input_2 [1, 43844, 1]` |
| Output names | `note`, `onset`, `contour` | Matched by substring (`"note"`, `"onset"`, `"contour"`) |
| Frame count `T` | `172` (`center=True`, `hop=256`) | Dynamic `note_shape[-2]` (`frame_rate_hz = 22050 / 256`) |
| Pitch range | **MIDI 28–88 (`num_pitches=61`)** | **MIDI 21–108 (`midi_offset=21, num_pitches=88`)** |
| Output shapes | `note/onset [1, 172, 61]`, `contour [1, 172, 183]` | Default `note/onset [1, T, 88]`, `contour [1, T, 264]` |

To load a MIDI 28–88 checkpoint in `OnnxBasicPitchTranscriber`, construct
`BasicPitchConfig` explicitly with `midi_offset = 28`, `num_pitches = 61`,
`contour_bins_per_semitone = 3`, and `frame_rate_hz = 22050.0 / 256.0`.

Known script caveats in `train_transcriber_onnx.py`:
- `torch.stft(..., return_complex=True)` + `spec.abs()` fails legacy
  TorchScript `torch.onnx.export(..., opset_version=17)`.
- `self.conv(mag).mean(dim=2)` pools across the entire frequency axis, losing
  pitch-bin localization; replace with a frequency-preserving projection/CQT
  backbone before serious training.
- `AudioMidiDataset` always slices the first `43844` samples (~1.99 s) of each
  WAV instead of random/strided windowing.
- Despite earlier docs, the script does not run `onnxruntime` verification after
  export, and `WideRangeTranscriber` has no recurrent (RNN) layers.
- In `basic_pitch_decoder.cpp`, sliding `kHopSamples = 21922` (`85.63` frames)
  while keeping `86` frames (`43..129` for `T = 172`) introduces ~`0.37` frames
  (`~4.3 ms`) drift per window on long audio.

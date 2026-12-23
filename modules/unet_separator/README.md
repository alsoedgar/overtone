# `ovt_unet_separator` — Pure C++20 Spectral U-Net 4-Stem Separator

A compact, self-contained 4-stem audio source separator (`vocals`, `bass`, `drums`, `other`) trained from scratch in pure C++20 on top of `ovt_core` and `ovt_ml`, with zero Python, PyTorch, or ONNX dependencies.

## Architecture

Input audio is framed with a periodic Hann STFT (`sample_rate = 16000`, `fft_size = 512`, `hop_size = 128`, 257 linear bins spanning 0–8 kHz), zero-padded by `fft_size` on both ends so every real sample sits strictly in the constant-overlap-add (`win_sq_sum = 1.5`) interior. Linear STFT power is pooled into 64 contiguous mel-spaced bands and log-compressed with exact per-patch gain invariance:

```text
x = log1p(4.0 * band_mag / patch_peak) / log1p(4.0)   # shape [N, 1, 64, 16]
```

```text
Input [N, 1, 64, 16]
  │
  ├─► Enc1: Conv2d(1→8, k=3, p=1) + LeakyReLU(0.1) ──(skip1: [N,8,64,16])──┐
  │     └─► MaxPool2d(2×2) → [N, 8, 32, 8]                                  │
  │           │                                                             │
  │           ├─► Enc2: Conv2d(8→12, k=3, p=1) + LeakyReLU(0.1) ─(skip2)─┐  │
  │           │     └─► MaxPool2d(2×2) → [N, 12, 16, 4]                  │  │
  │           │           │                                              │  │
  │           │           ▼                                              │  │
  │           │     Bottleneck: Conv2d(12→16, k=3, p=1) + LeakyReLU(0.1) │  │
  │           │           │                                              │  │
  │           │           ▼                                              │  │
  │           │     Upsample2dNearest → [N, 16, 32, 8]                   │  │
  │           │     ConcatChannels(skip2) → [N, 28, 32, 8] ◄─────────────┘  │
  │           │     Dec2: Conv2d(28→12, k=3, p=1) + LeakyReLU(0.1)          │
  │           │           │                                                 │
  │           ▼           ▼                                                 │
  │                 Upsample2dNearest → [N, 12, 64, 16]                     │
  │                 ConcatChannels(skip1) → [N, 20, 64, 16] ◄───────────────┘
  │                 Dec1: Conv2d(20→8, k=3, p=1) + LeakyReLU(0.1)
  │                       │
  │                       ▼
  │                 Head: Conv2d(8→4, k=1, p=0) + Sigmoid
  ▼
Output masks [N, 4, 64, 16]  (vocals, bass, drums, other)
```

Total trainable parameters: **7,220** (`models/unet_synth.ovtmlw`: **29,328 bytes** in `OVTMLW01` little-endian binary format).

During inference (`UNetSeparator::Separate`), sliding-window patches (50% overlap, floored Hann patch window) predict 64-band soft masks that are piecewise-linearly interpolated between band centers back to 257 STFT bins, renormalized to sum to 1.0 at every time-frequency bin (exact partition-of-unity), applied to the complex STFT (shared across channels for stereo mixes), and inverted via `overtone::core::Istft`. Inputs whose sample rate differs from `config.sample_rate` are resampled for analysis/synthesis and returned at the original rate and frame count.

## Training Benchmark (Synthetic Multitrack Stems)

The bundled weights come from this Release build run on Windows with MSVC.

```text
train_unet --epochs 28 --train-clips 80 --val-clips 12 --lr 0.0025 --mag-weight 0.45 --seed 161 --augment --output modules/unet_separator/models/unet_synth.ovtmlw
```

`--augment` expands the tempo range to 68–178 BPM, varies each part by
−6 to +4 dB and sometimes removes a part before mixing. Validation uses
unchanged synthetic clips. Training emphasizes active frequency bins.
Validation mask MSE fell from 0.21525 to 0.03910 at epoch 26.

| Validation SDR (dB) | Vocals | Bass | Drums | Other | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial weights | 1.14 | 1.87 | −2.50 | 0.57 | 0.27 |
| Selected weights | 7.59 | 14.12 | 7.17 | 5.42 | 8.57 |

These are synthetic model-selection results. See the
[separate remix evaluation](../../ml/benchmarks/README.md) for a comparison
with the previous weights. At inference the separator subtracts the three
named parts from the full-rate input to obtain Other, preserving high
frequencies above the network's 8 kHz limit.

## CLI Usage

```text
train_unet [--epochs N] [--train-clips N] [--val-clips N] [--lr F]
           [--seed U] [--duration SEC] [--mag-weight F] [--stride N]
           [--augment] [--output PATH]
```

## Tests

Registered in CTest as `unet_separator_unit_tests` (`test_unet_separator`):
- Forward output shapes, bounds, nonzero finite gradients, and central finite-difference gradient verification across encoder, bottleneck, decoder, skip path, and output head.
- `SaveWeights` / `LoadWeights` round-trip exact mask identity.
- Short end-to-end training loop reducing train/validation MSE and lifting validation mask argmax accuracy.
- `UNetSeparator::Separate` shape/sample-rate preservation, partition-of-unity reconstruction (`> 40 dB`), and held-out SDR improvement over untrained weights using `models/unet_synth.ovtmlw`.

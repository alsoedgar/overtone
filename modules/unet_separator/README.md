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

Training uses `train_unet` with AdamW (`overtone::ml::AdamOptimizer`, `grad_clip_norm = 5.0`) minimizing MSE against power-domain ideal ratio masks (`M_s = |S_s|^2 / (sum_k |S_k|^2 + eps)`).

Command used to produce `models/unet_synth.ovtmlw` (Release build, GCC 14.2.0, `-O3`, single-threaded CPU):

```text
train_unet --epochs 20 --train-clips 20 --val-clips 6 --lr 0.004 --mag-weight 0.0 --seed 42 \
  --output modules/unet_separator/models/unet_synth.ovtmlw
```

- Train patches: `260` (20 clips × 1.6 s, non-overlapping 16-frame patches, seeds `1042..1061`)
- Held-out validation patches: `78` (6 clips × 1.6 s, seeds `100042..100047`)
- Runtime: **35.79 s**
- Checkpoint selected by lowest validation mask MSE (epoch 15): **`0.19915` → `0.04070`** (**4.89× reduction**)
- Loss trajectory (selected epochs):
  - Epoch 1: `train_loss=0.09881`, `val_mse=0.06800`
  - Epoch 5: `train_loss=0.05024`, `val_mse=0.04746`
  - Epoch 10: `train_loss=0.04233`, `val_mse=0.04308`
  - Epoch 15 (best): `train_loss=0.03799`, `val_mse=0.04070`
  - Epoch 20: `train_loss=0.03556`, `val_mse=0.04136`

### Held-Out Validation SDR (dB, `UNetSeparator` end-to-end)

| Model | vocals | bass | drums | other | mean |
|---|---:|---:|---:|---:|---:|
| Untrained (`seed=42`) | 1.06 | 1.63 | 0.11 | -0.97 | 0.46 |
| Trained (`unet_synth.ovtmlw`) | **7.80** | **11.22** | **6.52** | **4.83** | **7.59** |
| Gain vs. untrained | +6.74 | +9.59 | +6.41 | +5.80 | **+7.13** |
| 64-band Oracle IRM upper bound | 10.62 | 14.81 | 8.96 | 8.29 | 10.67 |

Per-stem validation mask MSE (`target_mean -> pred_mean`): `vocals=0.0504 (0.24->0.24)`, `bass=0.0203 (0.15->0.15)`, `drums=0.0344 (0.28->0.30)`, `other=0.0577 (0.33->0.29)`.

> **Scope & Limitations:** The committed `models/unet_synth.ovtmlw` checkpoint is trained solely on the deterministic synthetic 4-stem generator (vibrato mid-band harmonic melody, low-register harmonic bassline, kick/snare/hi-hat hits, and upper-mid polyphonic chord pads). It serves as a reproducible, ground-up C++20 training and inference benchmark; separating real-world commercial recordings requires training on real multitrack datasets such as MUSDB18 (with substantially larger capacity and GPU/SIMD acceleration).

## CLI Usage

```text
train_unet [--epochs N] [--train-clips N] [--val-clips N] [--lr F]
           [--seed U] [--duration SEC] [--mag-weight F] [--stride N]
           [--output PATH]
```

## Tests

Registered in CTest as `unet_separator_unit_tests` (`test_unet_separator`):
- Forward output shapes, bounds, nonzero finite gradients, and central finite-difference gradient verification across encoder, bottleneck, decoder, skip path, and output head.
- `SaveWeights` / `LoadWeights` round-trip exact mask identity.
- Short end-to-end training loop reducing train/validation MSE and lifting validation mask argmax accuracy.
- `UNetSeparator::Separate` shape/sample-rate preservation, partition-of-unity reconstruction (`> 40 dB`), and held-out SDR improvement over untrained weights using `models/unet_synth.ovtmlw`.

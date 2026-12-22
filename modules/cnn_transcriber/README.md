# `cnn_transcriber` — Pure C++20 CQT Pitch & Onset CNN

A compact, self-contained C++20 polyphonic pitch and onset transcriber built directly on `ovt_core`, `ovt_spectral`, and `ovt_ml` (zero Python, PyTorch, or ONNX dependencies).

## Input Representation

Audio is analyzed with `overtone::spectral::CqtKernelBank` at `16000 Hz`, `hop_size = 256` (`16 ms`/frame), `bins_per_semitone = 1`, spanning MIDI `48..95` (C3–B6) so every target pitch in MIDI `48..83` (C3–B5, 36 semitones) has an exact 2nd-harmonic bin (`+12` semitones).

For each clip, magnitudes are peak-normalized before log compression (`log1p(10 * mag / peak) / log1p(10)`) to preserve relative harmonic ratios across volume levels. Each centered sliding window `[t-2..t+2]` forms an input tensor of shape `[N, 3, 36, 5]`:

1. `cqt_mag`: normalized log-CQT magnitude at `(t, p)`.
2. `temporal_delta_pos`: half-wave rectified temporal flux `max(0, mag(t, p) - mag(t-1, p))`.
3. `cqt_2nd_harmonic_aligned`: normalized log-CQT magnitude at `(t, p + 12)`.

## Model Architecture (`CqtPitchOnsetCnn`)

Total parameters: **13,390** (`models/cqt_cnn_synth.ovtmlw`: **53,978 bytes** / 52.7 KB).

- `Conv2d(3 -> 12, k=3, s=1, p=1)` + `LeakyReLu(0.1)` -> `[N, 12, 36, 5]`
- `Conv2d(12 -> 16, k=3, s=1, p=1)` + `LeakyReLu(0.1)` -> `[N, 16, 36, 5]`
- Main path: `Conv2d(16 -> 4, k=3, s=1, p=1)` + `LeakyReLu(0.1)` -> center column `[N, 4, 36, 1]` -> dual `Linear(144 -> 36)` heads for `frame_logits` and `onset_logits` (with prior biases `-2.0` and `-3.5`).
- Pitch-local residual path: `Conv2d(16 -> 2, k=3, s=1, p=1)` center column added directly to `[frame_logits, onset_logits]`.

Both heads are trained with positive-weighted binary cross-entropy built on `overtone::ml::BinaryCrossEntropyWithLogitsLoss` (`frame_pos_weight = 3.0`, `onset_pos_weight = 12.0`, `onset_loss_weight = 1.5`) and `overtone::ml::AdamOptimizer`.

### Decoding (`CqtCnnTranscriber`)

1. Peak-pick `onset_prob >= 0.5` with a 3-frame (`48 ms`) minimum inter-onset gap.
2. Require `frame_prob >= 0.5` within `[onset_t, onset_t + 2]` (`32 ms`) to accommodate attack ramps and CQT window lag.
3. Grow each active note until the next same-pitch onset or sustained drop below `0.5` (bridging single-frame dips).
4. Filter notes shorter than `45 ms` and estimate velocity from peak raw CQT magnitude normalized across the clip.

## Empirical Results (CPU Release Build)

Synthetic dataset: deterministic mix of monophonic melodies, random polyphonic notes (1–3 concurrent voices), and harmonic intervals/triads across MIDI `48..83`, with varied harmonic counts (`1..6`), power-law and exponential harmonic decay, ADSR envelopes, `±10` cents detuning, random/zero phases, and additive white noise (`20–42 dB` SNR).

Training run: `train_cqt_cnn --epochs 12 --train-clips 64 --val-clips 24 --lr 0.003 --seed 42 --output modules/cnn_transcriber/models/cqt_cnn_synth.ovtmlw` (`6,016` training frames, `88.82s` single-threaded CPU).

| Stage | Train Loss (f / o) | Val Loss (f / o) | Frame P / R / F1 | Onset Frame P / R / F1 | Note Onset (±50 ms) P / R / F1 |
| --- | --- | --- | --- | --- | --- |
| Baseline (untrained) | — | 0.4136 / 0.1019 | — / — / 0.0000 | — / — / 0.0000 | — / — / 0.0000 |
| Epoch 1 | 0.0498 / 0.0272 | 0.0359 / 0.0129 | 0.9473 / 0.9237 / 0.9354 | 0.5157 / 0.8394 / 0.6389 | 0.9593 / 0.8613 / 0.9077 |
| Epoch 4 | 0.0056 / 0.0060 | 0.0376 / 0.0126 | 0.9507 / 0.9315 / 0.9410 | 0.6829 / 0.8175 / 0.7442 | 0.9746 / 0.8394 / 0.9020 |
| **Epoch 9 (best)** | **0.0021 / 0.0029** | **0.0551 / 0.0155** | **0.9533 / 0.9268 / 0.9399** | **0.6988 / 0.8467 / 0.7657** | **0.9835 / 0.8686 / 0.9225** |
| Epoch 12 | 0.0018 / 0.0026 | 0.0632 / 0.0164 | 0.9587 / 0.9240 / 0.9410 | 0.7778 / 0.8175 / 0.7972 | 0.9667 / 0.8467 / 0.9027 |

### Architecture Ablation: Why Cross-Pitch Heads Matter

On an identical 10-epoch split (`train=64`, `val=24`, `duration=1.5s`, `seed=42`), a purely local translational stack (`Conv2d(3->12->16->2)`, 2,370 params) achieved `frame F1 = 0.8279`, `onset_frm F1 = 0.7151`, and `note_onset F1 = 0.8500`, and decoded the unseen `C4, E4, G4` triad as **6 notes** (`60, 64, 67` plus overtone ghosts `72, 76, 79`). Adding cross-pitch `Linear` heads alongside the local conv residual enables subharmonic-aware suppression across the 3-octave range, lifting frame/note-onset F1 above `0.92` and decoding the unseen `C4, E4, G4` triad (`[0.100, 0.850]`) cleanly as exactly 3 notes (`60, 64, 67`, `[0.096, 0.864]`).

## CLI Usage

```bash
./build/modules/cnn_transcriber/train_cqt_cnn \
  --epochs 12 \
  --train-clips 64 \
  --val-clips 24 \
  --lr 0.003 \
  --seed 42 \
  --output modules/cnn_transcriber/models/cqt_cnn_synth.ovtmlw
```

Supported flags: `--epochs`, `--train-clips`, `--val-clips`, `--batch-size`, `--lr`, `--seed`, `--frame-pos-weight`, `--onset-pos-weight`, `--output`.

## Limitations

Training on synthetic instruments establishes and validates the complete ground-up C++20 CQT feature extraction, CNN forward/backward pass, weighted BCE training, serialization, and decoding pipeline. Real-world multi-instrument generalization (piano resonance, guitar pluck transients, vibrato, room acoustics, and polyphony beyond 3 voices) requires training on real aligned corpora such as MAESTRO and GuitarSet.

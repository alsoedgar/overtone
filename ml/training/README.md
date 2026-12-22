# Offline Real-World ML Training & ONNX Export

Overtone keeps pure C++20 zero-dependency models (`*.ovtmlw`) for offline
demos and baseline testing, while competitive separation and transcription
models are trained offline with PyTorch and exported to ONNX for C++ inference
via `-DOVERTONE_USE_ONNXRUNTIME=ON`.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r ml/training/requirements.txt
```

## 4-Stem Separator (`train_separator_onnx.py`)

Trains a stereo complex/magnitude U-Net mask estimator on paired stem folders
(e.g. MUSDB18-HQ structure: `<split>/<track>/{mixture,vocals,bass,drums,other}.wav`).

```bash
python ml/training/train_separator_onnx.py \
  --data-root /path/to/musdb18hq \
  --out-onnx out/separator_unet.onnx \
  --epochs 40 \
  --batch-size 8 \
  --sample-rate 16000
```

Outputs a verified ONNX graph matching Overtone's chunked `[batch, 2, samples]`
tensor interface and logs held-out mean SDR (dB).

## Polyphonic Transcriber (`train_transcriber_onnx.py`)

Trains a multi-head frame + onset + pitch-contour CRNN covering **MIDI 28–88**
(low bass E1 through high guitar E6), accepting `<audio>.wav` + `<audio>.mid`
pairs (such as MAESTRO or GuitarSet-derived MIDI renders).

```bash
python ml/training/train_transcriber_onnx.py \
  --data-root /path/to/audio_midi_pairs \
  --out-onnx out/transcriber_midi28_88.onnx \
  --epochs 30 \
  --batch-size 8 \
  --sample-rate 22050
```

Exports ONNX outputs `[notes, onsets, contours]` and validates execution with
`onnxruntime`.

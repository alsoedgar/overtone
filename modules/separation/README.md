# Stage 2: Instrument / Stem Separation (`ovt_separation`)

Implements the `overtone::core::Separator` interface with two backends:

1. **`HpssSeparator`** — Zero-dependency ground-up DSP baseline based on D. FitzGerald, *"Harmonic/Percussive Separation Using Median Filtering"* (DAFx 2010), extended with Wiener soft masks, smooth frequency crossovers, and stereo mid/side vocal routing.
2. **`OnnxDemucsSeparator`** — Optional HTDemucs (Demucs v4) execution wrapper guarded by `OVERTONE_USE_ONNXRUNTIME` / `OVT_USE_ONNXRUNTIME`.

## HPSS / Wiener Baseline

`HpssSeparator` provides both:

- `SeparateHarmonicPercussive(const AudioBuffer& mix)` returning `{ harmonic, percussive }` for direct preprocessing (for example, feeding clean harmonic audio to transcription or percussive audio to onset/beat tracking).
- `Separate(const AudioBuffer& mix)` returning `overtone::core::StemSet { vocals, bass, drums, other }`.

### Signal Flow & Invariants

1. **STFT analysis**: Periodic Hann window (`fft_size = 2048`, `hop_size = 512`), analyzed per channel via `overtone::core::Stft`.
2. **Joint magnitude estimate**: For multichannel inputs, computes $\sqrt{\frac{1}{C}\sum_c |X_c|^2}$ so out-of-phase stereo material retains full energy in the median filter estimates.
3. **Median filtering**: Horizontal median across time (`harmonic_kernel = 17`) yields $H$, and vertical median across frequency (`percussive_kernel = 17`) yields $P$, using `overtone::core::ComputeMedian` with a single reusable scratch buffer and truncated boundary windows.
4. **Wiener soft masks** ($p = 2.0$):
   $$m_h = \frac{H^p}{H^p + P^p}, \qquad m_p = 1 - m_h$$
   ensuring exact partition of unity ($m_h + m_p = 1$).
5. **4-stem routing** (preserving exact partition of unity before ISTFT):
   - `drums`: $m_p \cdot X$
   - `bass`: $m_h \cdot w_{\text{bass}}(f) \cdot X$ (raised-cosine crossover from `bass_low_hz = 250` to `bass_high_hz = 360`)
   - `vocals`: $m_h \cdot w_{\text{vocal}}(f) \cdot w_{\text{center}}(t, f) \cdot X$ (mid-band `250–4000 Hz`; for stereo inputs weighted by Wiener mid/side ratio $\frac{|M|^2}{|M|^2 + |S|^2}$)
   - `other`: $m_h \cdot \bigl((1 - w_{\text{bass}}(f)) - w_{\text{vocal}}(f) w_{\text{center}}(t, f)\bigr) \cdot X$

Because ISTFT is linear over identical analysis/synthesis windows, the four stems sum back to `Istft(Stft(mix))` to floating-point precision.

### Pragmatic Limitations vs. Neural Stem Separation

- **Overlapping mid-band harmonic instruments**: Lead vocals, guitars, keys, brass, and strings share the `250–4000 Hz` band. Mono mixes route all mid-band harmonic content to `vocals`, and stereo center-panned guitars/pianos also leak into `vocals`.
- **Harmonic/percussive ambiguity**: Heavy vocal vibrato or fast arpeggios can bleed into `drums`, while pitched kick/tom fundamentals and sustained cymbal washes can leak into `bass` or `other`.
- **Bass upper harmonics**: Overtones above `360 Hz` route into `vocals` or `other` rather than staying attached to the `bass` fundamental.
- **No timbre modeling**: Unlike HTDemucs, HPSS cannot recognize voice vs. guitar timbre or undo reverb/masking between overlapping sources.

## Enabling HTDemucs via `demucs-onnx`

The default build keeps zero external dependencies; `OnnxDemucsSeparator::IsAvailable()` returns `false` and `Separate()` throws a `std::runtime_error` with build instructions.

### Exporting HTDemucs to ONNX

Standard PyTorch HTDemucs contains ops that break direct ONNX tracing (`torch.stft`/`torch.istft` complex tensors, fused `aten::_native_multi_head_attention`, `fractions.Fraction` segmentation config, and `random.randrange` in the cross-transformer). Export with [`demucs-onnx`](https://github.com/HRSadeghi/demucs-onnx) (or equivalent wrapper that externalizes STFT/ISTFT):

1. Set up a Python environment with PyTorch, `demucs`, and ONNX Runtime, and install `demucs-onnx`:
   ```bash
   pip install torch demucs onnx onnxruntime
   pip install "git+https://github.com/HRSadeghi/demucs-onnx.git#subdirectory=python"
   ```
2. Export your target HTDemucs variant (`htdemucs`, `htdemucs_ft`, or `htdemucs_6s`) using the package's exporter so STFT/ISTFT remain outside the graph (matching `segment_samples = 343980` at `44100 Hz`, `overlap = 0.25`) and fused multi-head attention, `Fraction`, and `randrange` ops are removed.
3. Expected externalized I/O contract (matched against `overtone::core::Stft`/`Istft` with `fft_size = 4096`, `hop_size = 1024`, periodic Hann window, Nyquist bin dropped):
   - Time branch input: `[1, 2, segment_samples]` (`float32`)
   - Frequency branch input: `[1, 4, 2048, num_frames]` (`float32`, ordered `L_re, L_im, R_re, R_im`)
   - Output stems order: `[drums, bass, other, vocals]`

### Building with ONNX Runtime

```bash
cmake -B build -DOVERTONE_USE_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build
ctest --test-dir build --output-on-failure
```

When enabled, `ovt_separation` links `ovt_onnxruntime` (defining `OVT_USE_ONNXRUNTIME=1`), `OnnxDemucsSeparator::IsAvailable()` returns `true`, and `OnnxDemucsSeparator` initializes `Ort::Env` / `Ort::Session` with `overtone::core::ResampleAudio`, `Stft`, and `Istft` handling externalized transforms. Finish wiring the output-tensor post-processing/overlap-add loop to match the exact output signature emitted by your exported graph revision.

# ovt_spectral

Musical frequency analysis library in pure C++20 built on top of `overtone::core::FftInPlace` and `overtone::core::Stft`.

## Components

### Octave-Decimated Constant-Q Transform (`overtone/spectral/cqt.h`)

Uses sparse spectral kernels (Brown 1991; Brown & Puckette 1992) combined with a single top-octave template and recursive 2× anti-aliased octave decimation (Schörkhuber & Klapuri 2010).

- **Quality factor**:
  $Q = \frac{1}{2^{1/(12 B)} - 1}$, where $B$ is `bins_per_semitone`.
- **Window length**:
  $N_k = \lceil Q f_s / f_k \rceil$, centered at frame time $t_f = f \cdot H / f_s$ across every octave to eliminate inter-octave group delay skew.
- **Spectral kernel**:
  Each temporal kernel $g_k$ is windowed, scaled by $2 / \sum w[n]$ (unit-amplitude real sinusoids produce magnitude $\approx 1$), FFT-transformed, conjugated, and divided by $N_{\text{FFT}}$:
  $$K_k[m] = \frac{\overline{\mathrm{FFT}(g_k)[m]}}{N_{\text{FFT}}}$$
  Only coefficients with $|K_k[m]| \ge \text{sparsity\_threshold} \cdot \max_m |K_k[m]|$ are stored.
- **Anti-aliased decimation**:
  A 129-tap zero-phase Blackman-Harris windowed-sinc low-pass FIR filter (cutoff $0.225$ cycles/sample) decimates by $2\times$ per octave. Bins between the decimator passband limit ($0.40 f_s$) and Nyquist guard ($0.49 f_s$) are evaluated directly at octave 0; bins above the guard yield zero.

#### Public API (`namespace overtone::spectral`)

- `CqtConfig`: `sample_rate` (22050), `hop_size` (256), `min_midi` (21), `num_semitones` (88), `bins_per_semitone` (3), `sparsity_threshold` (0.005f), `window_type` (`kHann`).
- `CqtSpectrogram`: row-major `[frame * num_bins + bin]` magnitude matrix with `frequencies_hz`, `mag(frame, bin)`, `FrameToSec(frame)`, `BinToMidi(bin)`, and `BinToHz(bin)`.
- `CqtKernelBank`: precomputes and caches sparse kernels for repeated transforms; supports `frequency_scale` for harmonic projections.
- `ComputeCqt(audio, config)`: computes a standard CQT spectrogram.
- `ComputeHarmonicCqt(audio, harmonics, config)`: computes aligned CQT channels evaluated at $h \cdot f_k$ on a shared base pitch grid.

### Spectral Peak Refinement (`overtone/spectral/peak_refinement.h`)

- `ParabolicInterpolatePeak(left, center, right)`: log-magnitude quadratic fit returning fractional offset $\delta \in [-0.5, 0.5]$.
- `EstimateInstantaneousFrequencies(spec)`: phase-vocoder frequency estimation using wrapped phase deviation:
  $$f_{\text{inst}}[f, k] = \frac{k f_s}{N} + \frac{\operatorname{wrap}_{[-\pi,\pi]}(\phi_f[k] - \phi_{f-1}[k] - 2\pi H k / N) \cdot f_s}{2\pi H}$$
- `ExtractRefinedPeaks(spec, frame, min_db_below_peak, max_peaks)`: local peak picking with log-parabolic interpolation and phase-vocoder frequency verification when consecutive frames are phase-coherent.

## Standalone Build & Test

```powershell
cmake -S modules/spectral -B modules/spectral/build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build modules/spectral/build -j 4
ctest --test-dir modules/spectral/build --output-on-failure
```

# Shared Research Knowledge Base

Algorithmic specifications and parameters from primary MIR literature used across all four modules.

## Stage 1 — Shazam-Style Audio Fingerprinting (Avery Wang, 2003)
- Reference: A. Wang, *"An Industrial-Strength Audio Search Algorithm"*, ISMIR 2003.
- Downsample input audio to mono `11025 Hz` (anti-aliased windowed-sinc resampling) — Nyquist `5512.5 Hz` retains vocal/instrument fundamentals and harmonics while keeping fingerprint compact and fast.
- STFT: `fft_size = 1024`, `hop_size = 256` (`~23.2 ms` per frame, `~10.77 Hz` per bin), Hann window.
- Constellation map: 2D local-maxima peak picking in a `(time_radius, freq_radius)` neighborhood plus adaptive magnitude threshold (discard amplitude after selection for gain/EQ invariance). Optionally cap top-K peaks per frame/band to keep peak density uniform across quiet and loud passages.
- Combinatorial target-zone hashing:
  - For each anchor `(f1, t1)`, pair with up to `fan_value` (e.g., 5–15) target peaks `(f2, t2)` inside `[t1 + min_dt, t1 + max_dt]` and `|f2 - f1| <= max_df`.
  - Pack into 32-bit hash: `f1` (10 bits, 0..1023), `f2` (10 bits, 0..1023), `dt = t2 - t1` (12 bits, 0..4095). Wait: with `fft_size = 1024`, `num_bins = 513 <= 1023`, so every bin fits losslessly in 10 bits!
  - Store inverted index entry `{ uint32_t track_id, uint32_t anchor_time_frame }` (64-bit record!) per 32-bit hash.
- Time-offset histogram matching:
  - For each matching hash between query time `t_q` and DB entry `(track_id, t_db)`, increment histogram bin `(track_id, delta = int32_t(t_db) - int32_t(t_q))`.
  - Score = max peak count across all `delta` bins for a track (plus margin/ratio vs. second-best offset or runner-up track for confidence).

## Stage 2 — Instrument / Stem Separation
- Ground-up DSP baseline: D. FitzGerald, *"Harmonic/Percussive Separation Using Median Filtering"*, DAFx 2010.
  - STFT: `fft_size = 2048` (or `4096` for sharper bass resolution), `hop_size = 512`, periodic Hann window, COLA-normalized ISTFT.
  - Compute magnitude spectrogram `M[t, f]`.
  - Horizontal median filter across time (kernel `L_h`, e.g., 17–31 frames) -> `H_med[t, f]`.
  - Vertical median filter across frequency (kernel `L_v`, e.g., 17–31 bins) -> `P_med[t, f]`.
  - Wiener-type soft masks (exponent `p = 2.0`):
    - `mask_h = H^p / (H^p + P^p + eps)`
    - `mask_p = P^p / (H^p + P^p + eps)`
  - Notice `mask_h + mask_p == 1` (exact complex spectrogram energy partition before phase distortion!).
  - Pragmatic 4-stem DSP routing (`vocals`, `bass`, `drums`, `other`) from the HPSS decomposition:
    - `drums`: percussive masked STFT (`mask_p * X`) — plus optional broadband kick/snare/hi-hat refinement.
    - `bass`: harmonic masked STFT weighted by smooth low-pass crossover (`< 250 Hz` core, rolloff to `350 Hz`).
    - `vocals`: harmonic masked STFT mid-band (`250 Hz – 4000 Hz`) weighted by spectral-prominence / center-channel preference (for stereo mixes, mid/side center boost `(L+R)/2` vs `(L-R)/2`!).
    - `other`: residual harmonic STFT (`1 - bass_w - vocal_w`, ensuring exact linear sum `bass + vocals + other + drums ≈ mix`!).
- Pretrained ML path (documented & scaffolded via `Separator`):
  - **HTDemucs (Demucs v4)** exported to ONNX via `demucs-onnx` runs cleanly in C++ via ONNX Runtime (`Ort::Session`) with STFT/ISTFT kept outside the ONNX graph (reusing `overtone::core::stft`/`istft`!).
  - Export pitfalls solved by `demucs-onnx`: externalize complex STFT/iSTFT, replace fused `nn.MultiheadAttention` with explicit `Linear`/`bmm`/`softmax`, remove dynamic `Fraction`/`randrange` ops.

## Stage 3 — Audio-to-MIDI Transcription
- Ground-up DSP path:
  - Spectral-flux onset detection (half-wave rectified log-compressed magnitude difference) + adaptive moving-median threshold + local peak picking + refractory period (`~50 ms`).
  - **YIN** monophonic pitch estimation (de Cheveigné & Kawahara, 2002):
    - Difference function `d_t(tau) = sum_{j=0}^{W-1} (x[j] - x[j+tau])^2`
    - CMNDF: `d'(0) = 1`, `d'(tau) = d(tau) / ((1/tau) * sum_{k=1}^{tau} d(k))`
    - First dip below absolute threshold (`0.10–0.15`), followed by local minimum search in that valley and **parabolic interpolation** for sub-sample lag accuracy (`< 5 cents`).
  - **Polyphonic iterative harmonic-salience transcriber**:
    - For active note/chord frames (high-resolution STFT `fft_size = 4096` at `22050 Hz` or `44100 Hz`), compute harmonic summation salience across MIDI pitches `21..108` (`sum_{h=1}^{H} w_h * mag(h * f0)` with decaying `w_h = gamma^(h-1)`), greedily pick strongest pitch above threshold, peel/subtract its harmonic template energy from the working magnitude frame, and repeat up to `max_polyphony` (e.g., 6), suppressing octave ghost errors!
    - Track pitch activations across time with onset gating and minimum note duration (`>= 50–60 ms`), emitting `NoteEvent`s with velocity proportional to normalized RMS/peak energy.
  - **Standard MIDI File (SMF Format 0) writer** built from scratch in C++20 (variable-length quantities, big-endian headers, tempo meta-event `FF 51 03`, Note On/Off, pitch bend `0xE0`).
- Pretrained ML path (decoder implemented from scratch + optional ONNX backend via `Transcriber`):
  - **Spotify Basic Pitch** (22050 Hz mono, ~2 s windows): 3 output heads `[1, T, 88]` `note`, `[1, T, 88]` `onset`, `[1, T, 264]` `contour` (3 bins/semitone, MIDI 21..108).
  - Decoder thresholds: `onset_thresh = 0.5f`, `frame_thresh = 0.3f`, `min_note_length_sec = 0.058–0.127s`, contour pitch-bend extraction.

## Stage 4 — Sheet Music & Tabs
- **Beat Tracking** — D. P. W. Ellis (2007), *"Beat Tracking by Dynamic Programming"*:
  - Estimate global tempo period `tau_0` (frames) from autocorrelation of onset novelty envelope weighted by a log-Gaussian tempo prior centered around `120 BPM` (`sigma_oct = 1.0`).
  - DP recurrence over onset envelope `O[t]`:
    - `score[t] = O[t] + max_{tau in [round(0.5*tau_0), round(2.0*tau_0)]} (score[t - tau] - alpha * (log(tau / tau_0))^2)`
    - Backtrack from the max in the last `tau_0` frames (or global tail peak).
    - Typical `alpha`: `100` (normalized onset curve with std ≈ 1, or scaled appropriately to onset envelope peak — document and tune cleanly!).
- **Key Estimation** — Krumhansl-Schmuckler (1990) probe-tone profiles (Pearson correlation over 12 rotations × 2 modes):
  - Major (C): `{6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88}`
  - Minor (C): `{6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17}`
  - Fifths mapping for MusicXML (`C=0, G=1, D=2, A=3, E=4, B=5, F#=6, F=-1, Bb=-2, Eb=-3, Ab=-4, Db=-5, Gb=-6`; minor shares relative major's fifths).
- **Dynamic Quantization**:
  - Convert note start/end seconds to fractional beat positions using `BeatGrid` (piecewise linear interpolation across tracked beats, extrapolating with `bpm` beyond ends).
  - Snap to configurable tick grid (`divisions = 4` ticks/quarter = 16th-note grid, or `12` ticks/quarter to support both 16ths and triplets cleanly!).
  - Split notes crossing measure boundaries into tied segments (`<tie type="start"/>` / `<tie type="stop"/>`).
- **Viterbi Tablature Optimizer**:
  - Supported tunings (ordered highest-pitch string `1` to lowest-pitch string `N`):
    - Guitar Standard (6): `E4(64), B3(59), G3(55), D3(50), A2(45), E2(40)`
    - Guitar Drop D (6): `E4(64), B3(59), G3(55), D3(50), A2(45), D2(38)`
    - Bass Standard (4): `G2(43), D2(38), A1(33), E1(28)`
    - Ukulele Standard (4): `A4(69), E4(64), C4(60), G4(67)`
  - Chord/event grouping: group simultaneous quantized notes at identical onset tick into chord states (valid subsets with distinct strings, capped beam/state count for safety).
  - Cost terms: fret span penalty (`span > 4` heavy), vertical hand-position shift (`|anchor_t - anchor_{t-1}|`), string skipping penalty (melodic transitions), open-string slight bonus (or configurable preference), high-fret penalty (especially thick wound strings).
- **MusicXML 4.0 Export**:
  - `<score-partwise version="4.0">` with proper `<divisions>`, `<key><fifths>..<mode>..`, `<time>`, `<clef>`, `<sound tempo="..."/>`, `<chord/>` tags, `<tie>`/`<tied>`, plus `<staff-details lines="N">` `<staff-tuning>` and `<notations><technical><string>..<fret>..`!

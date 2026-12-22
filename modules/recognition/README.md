# Stage 1 — Audio Fingerprinting & Recognition (`ovt_recognition`)

Ground-up C++20 implementation of Shazam-style constellation audio fingerprinting (A. Wang, *"An Industrial-Strength Audio Search Algorithm"*, ISMIR 2003) with zero external dependencies beyond `ovt_core`.

## Algorithm Summary

1. **Preprocess**: Mix input to mono and anti-alias downsample to `11025 Hz` via `overtone::core::ResampleAudio`.
2. **STFT**: Periodic Hann window with `fft_size = 1024`, `hop_size = 256` (`~23.2 ms` hop, `~10.77 Hz` bin width, `513` bins).
3. **Constellation Peak Picking (`ExtractPeaks`)**:
   - Finds 2D local maxima in `(peak_time_radius, peak_freq_radius)` excluding DC (`bin 0`), breaking flat plateaus deterministically in favor of the earlier `(frame, bin)`.
   - Filters peaks below `min_magnitude_db` relative to the global spectrogram peak magnitude and caps each frame to the top `max_peaks_per_frame` peaks.
4. **Combinatorial Hashing (`PairPeaksIntoHashes`)**:
   - Pairs each anchor `(t1, f1)` with up to `fan_value` forward target peaks `(t2, f2)` satisfying `min_time_delta <= t2 - t1 <= max_time_delta` and `|f2 - f1| <= max_freq_delta`.
   - Packs `(f1: 10 bits, f2: 10 bits, dt: 12 bits)` into a 32-bit key alongside `anchor_time_frame`.
5. **Offset-Histogram Matching (`FingerprintDatabase::Match`)**:
   - Stores 64-bit postings `{ uint32_t track_id, uint32_t anchor_time_frame }` per 32-bit hash.
   - Votes into per-track signed offset histograms `delta = t_db - t_query` and reports `offset_sec = best_delta * hop_size / target_sample_rate`.
   - Computes `confidence` in `[0, 1]` from the geometric mean of clamped query hit ratio and excess aligned hits above the per-offset background baseline.

## Binary Database Format (`OVTFPDB1`)

All integers are little-endian and floats are IEEE-754 binary32:

1. Magic header: 8 bytes (`OVTFPDB1`)
2. Version: `uint32_t` (`1`)
3. `FingerprintConfig`: 11 serialized fields (44 bytes)
4. Track table: `uint32_t num_tracks`, followed by `[uint32_t len][len bytes]` titles
5. Index table: `uint64_t num_buckets`, `uint64_t total_postings`, followed by hash-sorted buckets `[uint32_t hash][uint32_t count][count * (uint32_t track_id, uint32_t anchor_time_frame)]`
6. Footer: `uint32_t` FNV-1a checksum covering all preceding bytes

`Load()` validates the header, version, config bounds, remaining file size before every allocation, track ID ranges, posting count totals, checksum, and exact EOF before swapping state into the database.

## Public Headers

- `overtone/recognition/fingerprint.h`: `FingerprintConfig`, `SpectrogramPeak`, `HashEntry`, `PackHash`, `UnpackHash`, `ValidateFingerprintConfig`, `ExtractPeaks`, `PairPeaksIntoHashes`, `GenerateFingerprints`.
- `overtone/recognition/database.h`: `MatchResult`, `FingerprintDatabase`.

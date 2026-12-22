# Stage 1 — Audio Fingerprinting & Recognition (`ovt_recognition`)

Ground-up C++20 implementation of Shazam-style constellation audio fingerprinting (A. Wang, *"An Industrial-Strength Audio Search Algorithm"*, ISMIR 2003) with zero external dependencies beyond `ovt_core`.

## Algorithm Summary

1. **Preprocess**: Mix input to mono, subtract the sample mean to eliminate DC leakage, and anti-alias downsample to `11025 Hz` via `overtone::core::ResampleAudio`.
2. **STFT**: Periodic Hann window with `fft_size = 1024`, `hop_size = 256` (`~23.2 ms` hop, `~10.77 Hz` bin width, `513` bins).
3. **Constellation Peak Picking (`ExtractPeaks`)**:
   - Finds 2D local maxima in `(peak_time_radius, peak_freq_radius)` excluding DC (`bin 0`), breaking flat plateaus deterministically in favor of the earlier `(frame, bin)`.
   - Filters candidates below `min_magnitude_db` relative to the global spectrogram peak magnitude.
   - When `use_adaptive_threshold` is enabled (default `true`), applies gain-invariant log-magnitude compression `log1p(100 * mag / global_max)` and subtracts a 2D box-averaged local background computed via a summed-area table before peak picking.
   - When `use_log_band_peaks` is enabled (default `true`), partitions `[1, num_bins)` into log-spaced octave-like bands and selects candidates round-robin up to `max_peaks_per_frame` so high-frequency noise cannot crowd out lower-mid tonal peaks.
4. **Combinatorial Hashing (`PairPeaksIntoHashes`)**:
   - Pairs each anchor `(t1, f1)` with up to `fan_value` forward target peaks `(t2, f2)` satisfying `min_time_delta <= t2 - t1 <= max_time_delta` (default `min_time_delta = 3`) and `|f2 - f1| <= max_freq_delta`.
   - Buckets candidates across `[min_time_delta, max_time_delta]` and selects round-robin (strongest peak first per bucket) so nearby transient bursts cannot starve mid- and long-range pairs.
   - Packs `(f1: 10 bits, f2: 10 bits, dt: 12 bits)` into a 32-bit key alongside `anchor_time_frame`.
5. **Offset-Histogram Matching (`FingerprintDatabase::Match`)**:
   - Stores 64-bit postings `{ uint32_t track_id, uint32_t anchor_time_frame }` per 32-bit hash.
   - When `query_dt_neighbors` is enabled (default `true`), probes `dt' in {dt - 1, dt, dt + 1}` clamped to `[min_time_delta, max_time_delta]` (exact weight `1.0`, neighbor weight `0.5`, deduplicated per query hash, track, and offset).
   - Applies mild IDF posting-list weighting `1 / log2(2 + postings.size())` to suppress common drum and noise collisions.
   - Evaluates smoothed windows over `[delta - match_time_tolerance, delta + match_time_tolerance]` (default `match_time_tolerance = 1`), reports `offset_sec` from the weighted centroid around `best_delta`, and breaks ties by wider neighborhood support and confidence.
   - Computes `confidence` in `[0, 1]` from the geometric mean of clamped query hit fraction and excess aligned weight above a regularized background baseline.

## Binary Database Format (`OVTFPDB1`)

All integers are little-endian and floats are IEEE-754 binary32:

1. Magic header: 8 bytes (`OVTFPDB1`)
2. Version: `uint32_t` (`2`; `Load()` also reads legacy version `1`)
3. `FingerprintConfig`:
   - Version `1`: 11 original fields (44 bytes); `Load()` defaults `use_log_band_peaks`, `use_adaptive_threshold`, `query_dt_neighbors` to `false` and `match_time_tolerance` to `0`, preserving the stored `min_time_delta`.
   - Version `2`: 11 original fields plus `uint32_t use_log_band_peaks`, `uint32_t use_adaptive_threshold`, `uint32_t query_dt_neighbors` (`0` or `1`), and `int32_t match_time_tolerance` (60 bytes total).
4. Track table: `uint32_t num_tracks`, followed by `[uint32_t len][len bytes]` titles
5. Index table: `uint64_t num_buckets`, `uint64_t total_postings`, followed by hash-sorted buckets `[uint32_t hash][uint32_t count][count * (uint32_t track_id, uint32_t anchor_time_frame)]`
6. Footer: `uint32_t` FNV-1a checksum covering all preceding bytes

`Load()` validates the header, version, config bounds, remaining file size before every allocation, track ID ranges, posting count totals, checksum, and exact EOF before swapping state into the database.

## Public Headers

- `overtone/recognition/fingerprint.h`: `FingerprintConfig`, `SpectrogramPeak`, `HashEntry`, `PackHash`, `UnpackHash`, `ValidateFingerprintConfig`, `ExtractPeaks`, `PairPeaksIntoHashes`, `GenerateFingerprints`.
- `overtone/recognition/database.h`: `MatchResult`, `FingerprintDatabase`.

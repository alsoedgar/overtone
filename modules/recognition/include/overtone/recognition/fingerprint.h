#ifndef OVT_RECOGNITION_FINGERPRINT_H_
#define OVT_RECOGNITION_FINGERPRINT_H_

#include <cstdint>
#include <vector>

#include "overtone/core/types.h"

namespace overtone::recognition {

inline constexpr int kHashFreqBits = 10;
inline constexpr int kHashTimeDeltaBits = 12;
inline constexpr std::uint32_t kHashFreqMask = (1u << kHashFreqBits) - 1u;
inline constexpr std::uint32_t kHashTimeDeltaMask =
    (1u << kHashTimeDeltaBits) - 1u;  // NOLINT(whitespace/indent_namespace)

struct FingerprintConfig {
  int target_sample_rate = 11025;
  int fft_size = 1024;
  int hop_size = 256;
  int peak_time_radius = 6;
  int peak_freq_radius = 6;
  // Relative to the track's global spectrogram peak magnitude.
  float min_magnitude_db = -35.0f;
  int max_peaks_per_frame = 5;
  int fan_value = 10;
  int min_time_delta = 3;
  int max_time_delta = 64;
  int max_freq_delta = 180;
  bool use_log_band_peaks = true;
  bool use_adaptive_threshold = true;
  bool query_dt_neighbors = true;
  int match_time_tolerance = 1;
};

struct SpectrogramPeak {
  int time_frame = 0;
  int freq_bin = 0;
  float magnitude = 0.0f;
};

struct HashEntry {
  std::uint32_t hash = 0;
  std::uint32_t anchor_time_frame = 0;
};

// Packs (f1: 10 bits, f2: 10 bits, dt: 12 bits) into a 32-bit landmark key.
inline std::uint32_t PackHash(int f1, int f2, int dt) {
  const std::uint32_t uf1 = static_cast<std::uint32_t>(f1) & kHashFreqMask;
  const std::uint32_t uf2 = static_cast<std::uint32_t>(f2) & kHashFreqMask;
  const std::uint32_t udt =
      static_cast<std::uint32_t>(dt) & kHashTimeDeltaMask;
  return (uf1 << (kHashFreqBits + kHashTimeDeltaBits)) |
         (uf2 << kHashTimeDeltaBits) | udt;
}

inline void UnpackHash(std::uint32_t hash, int* f1, int* f2, int* dt) {
  if (f1 != nullptr) {
    *f1 = static_cast<int>(
        (hash >> (kHashFreqBits + kHashTimeDeltaBits)) & kHashFreqMask);
  }
  if (f2 != nullptr) {
    *f2 = static_cast<int>((hash >> kHashTimeDeltaBits) & kHashFreqMask);
  }
  if (dt != nullptr) {
    *dt = static_cast<int>(hash & kHashTimeDeltaMask);
  }
}

void ValidateFingerprintConfig(const FingerprintConfig& config);

// Picks 2D local-maxima constellation landmarks within the configured radius,
// applying a peak-relative dB floor and per-frame top-K cap.
std::vector<SpectrogramPeak> ExtractPeaks(
    const overtone::core::Spectrogram& spec,
    const FingerprintConfig& config = {});

// Pairs anchor landmarks with forward target-zone peaks into landmark hashes.
std::vector<HashEntry> PairPeaksIntoHashes(
    const std::vector<SpectrogramPeak>& peaks,
    const FingerprintConfig& config = {});

std::vector<HashEntry> GenerateFingerprints(
    const overtone::core::AudioBuffer& audio,
    const FingerprintConfig& config = {});

}  // namespace overtone::recognition

#endif  // OVT_RECOGNITION_FINGERPRINT_H_

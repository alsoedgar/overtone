#ifndef OVT_SPECTRAL_PEAK_REFINEMENT_H_
#define OVT_SPECTRAL_PEAK_REFINEMENT_H_


#include <cstddef>
#include <vector>

#include "overtone/core/types.h"

namespace overtone::spectral {

struct RefinedPeak {
  double freq_hz = 0.0;
  double midi = 0.0;
  float magnitude = 0.0f;
  int bin_index = 0;
};

// Quadratic log-magnitude interpolation around a local peak bin, returning a
// fractional bin offset delta clamped to [-0.5, 0.5].
double ParabolicInterpolatePeak(float left_mag, float center_mag,
                                float right_mag);

// Estimates instantaneous frequency (in Hz) for every [frame, bin] entry of an
// STFT spectrogram using phase-vocoder unwrapped phase deviations. Frame 0 and
// silent bins fall back to the nominal bin center frequency.
std::vector<double> EstimateInstantaneousFrequencies(
    const overtone::core::Spectrogram& spec);

// Extracts local spectral peaks in `frame` above `min_db_below_peak` relative
// to the frame maximum, refined via log-parabolic interpolation and verified
// with phase-vocoder instantaneous frequency when phase coherence holds.
// Results are sorted by descending magnitude and truncated to `max_peaks`.
std::vector<RefinedPeak> ExtractRefinedPeaks(
    const overtone::core::Spectrogram& spec, int frame,
    float min_db_below_peak = -30.0f, std::size_t max_peaks = 12);

// Signed cents deviation from the nearest 12-TET semitone relative to
// `reference_a4_hz` (in [-50, 50]). Returns 0.0 for non-positive or non-finite
// frequencies.
double ComputeCentsError(double freq_hz, double reference_a4_hz = 440.0);

// Estimates global tuning deviation in cents (relative to A4 = 440 Hz) as the
// circular median across strong phase-coherent spectral peaks within
// [min_hz, max_hz]. Returns 0.0 on empty or silent spectrograms.
double EstimateTuningCentsOffset(const overtone::core::Spectrogram& spec,
                                 double min_hz = 60.0, double max_hz = 2000.0);

}  // namespace overtone::spectral

#endif  // OVT_SPECTRAL_PEAK_REFINEMENT_H_

#ifndef MNA_SPECTRAL_PEAK_REFINEMENT_H_
#define MNA_SPECTRAL_PEAK_REFINEMENT_H_

#include "mna/core/types.h"

#include <cstddef>
#include <vector>

namespace mna::spectral {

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
    const mna::core::Spectrogram& spec);

// Extracts local spectral peaks in `frame` above `min_db_below_peak` relative
// to the frame maximum, refined via log-parabolic interpolation and verified
// with phase-vocoder instantaneous frequency when phase coherence holds.
// Results are sorted by descending magnitude and truncated to `max_peaks`.
std::vector<RefinedPeak> ExtractRefinedPeaks(
    const mna::core::Spectrogram& spec, int frame,
    float min_db_below_peak = -30.0f, std::size_t max_peaks = 12);

}  // namespace mna::spectral

#endif  // MNA_SPECTRAL_PEAK_REFINEMENT_H_

#ifndef OVT_UNET_SEPARATOR_DATASET_H_
#define OVT_UNET_SEPARATOR_DATASET_H_


#include <cstdint>
#include <vector>

#include "overtone/core/types.h"
#include "overtone/ml/tensor.h"
#include "overtone/unet_separator/spectral_unet.h"

namespace overtone::unet_separator {

struct SyntheticClip {
  overtone::core::AudioBuffer mix;
  overtone::core::StemSet stems;
};

struct SpectralPatchSample {
  overtone::ml::Tensor input;   // [1, 1, freq_bins, patch_frames]
  overtone::ml::Tensor
      target;  // [1, 4, freq_bins, patch_frames] ideal ratio masks
};

// Generates a deterministic synthetic 4-stem clip where mix == sum(stems):
//   vocals: vibrato mid-band harmonic melody
//   bass:   low-register harmonic bassline
//   drums:  kick/snare/hi-hat hits
//   other:  upper-mid polyphonic chord pad
SyntheticClip GenerateSyntheticClip(std::uint32_t seed, int sample_rate = 16000,
                                    double duration_sec = 1.6,
                                    bool augment = false);

// Extracts normalized log-magnitude inputs and exact power-domain ideal ratio
// masks from a list of synthetic clips.
std::vector<SpectralPatchSample> ExtractPatchesFromClips(
    const std::vector<SyntheticClip>& clips, const UNetConfig& config,
    const BandMapping& mapping, int stride_frames = 0);

}  // namespace overtone::unet_separator

#endif  // OVT_UNET_SEPARATOR_DATASET_H_

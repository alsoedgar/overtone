#ifndef MNA_UNET_SEPARATOR_DATASET_H_
#define MNA_UNET_SEPARATOR_DATASET_H_

#include "mna/core/types.h"
#include "mna/ml/tensor.h"
#include "mna/unet_separator/spectral_unet.h"

#include <cstdint>
#include <vector>

namespace mna::unet_separator {

struct SyntheticClip {
  mna::core::AudioBuffer mix;
  mna::core::StemSet stems;
};

struct SpectralPatchSample {
  mna::ml::Tensor input;   // [1, 1, freq_bins, patch_frames]
  mna::ml::Tensor target;  // [1, 4, freq_bins, patch_frames] ideal ratio masks
};

// Generates a deterministic synthetic 4-stem clip where mix == sum(stems):
//   vocals: vibrato mid-band harmonic melody
//   bass:   low-register harmonic bassline
//   drums:  kick/snare/hi-hat hits
//   other:  upper-mid polyphonic chord pad
SyntheticClip GenerateSyntheticClip(std::uint32_t seed, int sample_rate = 16000,
                                    double duration_sec = 1.6);

// Extracts normalized log-magnitude inputs and exact power-domain ideal ratio
// masks from a list of synthetic clips.
std::vector<SpectralPatchSample> ExtractPatchesFromClips(
    const std::vector<SyntheticClip>& clips, const UNetConfig& config,
    const BandMapping& mapping, int stride_frames = 0);

}  // namespace mna::unet_separator

#endif  // MNA_UNET_SEPARATOR_DATASET_H_

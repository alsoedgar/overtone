#ifndef OVT_SEPARATION_HPSS_SEPARATOR_H_
#define OVT_SEPARATION_HPSS_SEPARATOR_H_


#include <string>
#include <vector>

#include "overtone/core/types.h"

namespace overtone::separation {

struct HpssConfig {
  int fft_size = 2048;
  int hop_size = 512;
  int harmonic_kernel = 17;
  int percussive_kernel = 17;
  float wiener_power = 2.0f;
  float bass_low_hz = 250.0f;
  float bass_high_hz = 360.0f;
  float vocal_low_hz = 250.0f;
  float vocal_high_hz = 4000.0f;
  // Harmonic mid-band vocal routing weight for mono mixes, in [0.0f, 1.0f].
  // Stereo mixes use mid/side center power weighting instead.
  float mono_vocal_weight = 0.6f;
  // When true, extends the vocal band upper taper to capture sibilance
  // (~4-8.8 kHz) while keeping the default baseline unchanged when false.
  bool include_vocal_sibilance = false;
};

struct HpssResult {
  overtone::core::AudioBuffer harmonic;
  overtone::core::AudioBuffer percussive;
};

struct HpssDiagnostics {
  overtone::core::StemSet stems;
  float harmonic_energy = 0.0f;
  float percussive_energy = 0.0f;
  float harmonic_ratio = 0.0f;
  float percussive_ratio = 0.0f;
  // Mean Wiener entropy (geometric / arithmetic mean) across frames in [0, 1].
  float spectral_flatness = 0.0f;
  int num_frames = 0;
  int num_bins = 0;
  // Row-major [num_frames * num_bins]; populated only when include_masks is
  // true.
  std::vector<float> mask_h;
  std::vector<float> joint_mag;
};

// FitzGerald (2010) median-filtering HPSS with Wiener soft masks and a
// partition-of-unity 4-stem frequency/mid-side routing baseline.
class HpssSeparator : public overtone::core::Separator {
 public:
  explicit HpssSeparator(HpssConfig config = {});

  std::string Name() const override;
  overtone::core::StemSet Separate(
      const overtone::core::AudioBuffer& mix) const override;
  HpssDiagnostics SeparateWithDiagnostics(
      const overtone::core::AudioBuffer& mix, bool include_masks = false) const;
  HpssResult SeparateHarmonicPercussive(
      const overtone::core::AudioBuffer& mix) const;

  const HpssConfig& config() const { return config_; }

 private:
  HpssConfig config_;
};

}  // namespace overtone::separation

#endif  // OVT_SEPARATION_HPSS_SEPARATOR_H_

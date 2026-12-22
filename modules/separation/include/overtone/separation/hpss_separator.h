#ifndef OVT_SEPARATION_HPSS_SEPARATOR_H_
#define OVT_SEPARATION_HPSS_SEPARATOR_H_

#include "overtone/core/types.h"

#include <string>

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
};

struct HpssResult {
  overtone::core::AudioBuffer harmonic;
  overtone::core::AudioBuffer percussive;
};

// FitzGerald (2010) median-filtering HPSS with Wiener soft masks and a
// partition-of-unity 4-stem frequency/mid-side routing baseline.
class HpssSeparator : public overtone::core::Separator {
 public:
  explicit HpssSeparator(HpssConfig config = {});

  std::string Name() const override;
  overtone::core::StemSet Separate(const overtone::core::AudioBuffer& mix) const override;
  HpssResult SeparateHarmonicPercussive(const overtone::core::AudioBuffer& mix) const;

  const HpssConfig& config() const { return config_; }

 private:
  HpssConfig config_;
};

}  // namespace overtone::separation

#endif  // OVT_SEPARATION_HPSS_SEPARATOR_H_

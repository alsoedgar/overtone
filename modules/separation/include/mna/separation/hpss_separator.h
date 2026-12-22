#ifndef MNA_SEPARATION_HPSS_SEPARATOR_H_
#define MNA_SEPARATION_HPSS_SEPARATOR_H_

#include "mna/core/types.h"

#include <string>

namespace mna::separation {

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
  mna::core::AudioBuffer harmonic;
  mna::core::AudioBuffer percussive;
};

// FitzGerald (2010) median-filtering HPSS with Wiener soft masks and a
// partition-of-unity 4-stem frequency/mid-side routing baseline.
class HpssSeparator : public mna::core::Separator {
 public:
  explicit HpssSeparator(HpssConfig config = {});

  std::string Name() const override;
  mna::core::StemSet Separate(const mna::core::AudioBuffer& mix) const override;
  HpssResult SeparateHarmonicPercussive(const mna::core::AudioBuffer& mix) const;

  const HpssConfig& config() const { return config_; }

 private:
  HpssConfig config_;
};

}  // namespace mna::separation

#endif  // MNA_SEPARATION_HPSS_SEPARATOR_H_

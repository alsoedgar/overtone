#ifndef OVT_SEPARATION_ONNX_DEMUCS_SEPARATOR_H_
#define OVT_SEPARATION_ONNX_DEMUCS_SEPARATOR_H_

#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include "overtone/core/types.h"

namespace overtone::separation {

struct DemucsConfig {
  int segment_samples = 343980;
  float overlap = 0.25f;
  int sample_rate = 44100;
  // Test-time equivariant random-shift averaging (0 = disabled; >= 1 averages
  // that many deterministically seeded padded time shifts).
  int shifts = 0;
  // Optional L/R stereo swap test-time augmentation (average with swapped L/R).
  bool stereo_swap_tta = false;
  // Reflect-pad beyond input edges instead of zero-padding to reduce STFT edge
  // ringing on short clips and track tails.
  bool reflect_pad = true;
  // When true, assign the mixture residual to |other| so sum(stems) == mix.
  // When false, return the model's raw |other| estimate (for ablations).
  bool residual_to_other = true;
  // Optional path to a 2-stem vocal specialist ONNX model (e.g., Mel-Band
  // RoFormer). When set, overrides |vocals| and keeps backing stems consistent
  // with accompaniment = mix - vocals.
  std::string vocal_specialist_model_path;
};

// Maps a signed frame index to [0, len) using non-repeating edge reflection
// (safe for len == 0 or len == 1 and arbitrary negative/large offsets).
std::size_t ReflectPadIndex(std::ptrdiff_t idx, std::size_t len);

// Replaces stems->vocals with specialist_vocals and reconciles backing stems
// with accompaniment = mix - specialist_vocals. When residual_to_other is true,
// assigns the exact residual to stems->other so sum(stems) == mix. When false,
// scales non-empty backing stems proportionally to match accompaniment energy
// (preserving relative backing balance, or putting accompaniment in other if
// base backing energy is silent).
void ApplyVocalSpecialistOverride(
    const overtone::core::AudioBuffer& mix,
    const overtone::core::AudioBuffer& specialist_vocals,
    bool residual_to_other, overtone::core::StemSet* stems);

// Optional HTDemucs / 2-stem vocal specialist backend executed via ONNX Runtime
// with externalized STFT/ISTFT handled by overtone::core.
class OnnxDemucsSeparator : public overtone::core::Separator {
 public:
  explicit OnnxDemucsSeparator(std::string model_path,
                               DemucsConfig config = {});
  ~OnnxDemucsSeparator() override;

  OnnxDemucsSeparator(const OnnxDemucsSeparator&) = delete;
  OnnxDemucsSeparator& operator=(const OnnxDemucsSeparator&) = delete;
  OnnxDemucsSeparator(OnnxDemucsSeparator&& other) noexcept;
  OnnxDemucsSeparator& operator=(OnnxDemucsSeparator&& other) noexcept;

  static bool IsAvailable();
  static std::string DetectExecutionProvider();
  static bool IsGpuAvailable();

  std::string Name() const override;
  std::string ActiveProvider() const;
  // Provider skipped or replaced on failure, or "none" when no fallback ran.
  std::string FallbackProvider() const;
  overtone::core::StemSet Separate(
      const overtone::core::AudioBuffer& mix) const override;
  overtone::core::StemSet SeparateWithProgress(
      const overtone::core::AudioBuffer& mix,
      const std::function<void(int done, int total)>& on_progress) const;

  const std::string& model_path() const { return model_path_; }
  const DemucsConfig& config() const { return config_; }

 private:
  struct Impl;

  std::string model_path_;
  DemucsConfig config_;
  mutable std::shared_ptr<Impl> impl_;
  mutable std::mutex impl_mutex_;
};

}  // namespace overtone::separation

#endif  // OVT_SEPARATION_ONNX_DEMUCS_SEPARATOR_H_

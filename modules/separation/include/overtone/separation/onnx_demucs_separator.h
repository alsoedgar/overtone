#ifndef OVT_SEPARATION_ONNX_DEMUCS_SEPARATOR_H_
#define OVT_SEPARATION_ONNX_DEMUCS_SEPARATOR_H_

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
};

// Optional HTDemucs (Demucs v4) backend executed via ONNX Runtime with
// externalized STFT/ISTFT handled by overtone::core.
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

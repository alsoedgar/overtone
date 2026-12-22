#ifndef MNA_SEPARATION_ONNX_DEMUCS_SEPARATOR_H_
#define MNA_SEPARATION_ONNX_DEMUCS_SEPARATOR_H_

#include "mna/core/types.h"

#include <memory>
#include <mutex>
#include <string>

namespace mna::separation {

struct DemucsConfig {
  int segment_samples = 343980;
  float overlap = 0.25f;
  int sample_rate = 44100;
};

// Optional HTDemucs (Demucs v4) backend executed via ONNX Runtime with
// externalized STFT/ISTFT handled by mna::core.
class OnnxDemucsSeparator : public mna::core::Separator {
 public:
  explicit OnnxDemucsSeparator(std::string model_path,
                               DemucsConfig config = {});
  ~OnnxDemucsSeparator() override;

  OnnxDemucsSeparator(const OnnxDemucsSeparator&) = delete;
  OnnxDemucsSeparator& operator=(const OnnxDemucsSeparator&) = delete;
  OnnxDemucsSeparator(OnnxDemucsSeparator&& other) noexcept;
  OnnxDemucsSeparator& operator=(OnnxDemucsSeparator&& other) noexcept;

  static bool IsAvailable();

  std::string Name() const override;
  mna::core::StemSet Separate(const mna::core::AudioBuffer& mix) const override;

  const std::string& model_path() const { return model_path_; }
  const DemucsConfig& config() const { return config_; }

 private:
  struct Impl;

  std::string model_path_;
  DemucsConfig config_;
  mutable std::unique_ptr<Impl> impl_;
  mutable std::mutex impl_mutex_;
};

}  // namespace mna::separation

#endif  // MNA_SEPARATION_ONNX_DEMUCS_SEPARATOR_H_

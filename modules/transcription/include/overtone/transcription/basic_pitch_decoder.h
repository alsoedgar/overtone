#ifndef OVT_TRANSCRIPTION_BASIC_PITCH_DECODER_H_
#define OVT_TRANSCRIPTION_BASIC_PITCH_DECODER_H_

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "overtone/core/types.h"

namespace overtone::transcription {

struct BasicPitchConfig {
  int midi_offset = 21;
  int num_pitches = 88;
  int contour_bins_per_semitone = 3;
  double frame_rate_hz = 22050.0 / 256.0;
  float onset_threshold = 0.5f;
  float frame_threshold = 0.3f;
  double min_note_sec = 0.058;
  bool include_pitch_bends = true;
  float min_contour_prob = 0.1f;
  float ghost_velocity_ratio = 0.32f;
  double ghost_window_sec = 0.04;
};

// Row-major posterior tensors matching Spotify Basic Pitch output heads:
//   note:    [num_frames, num_pitches]
//   onset:   [num_frames, num_pitches]
//   contour: [num_frames, num_pitches * contour_bins_per_semitone]
struct BasicPitchOutputs {
  int num_frames = 0;
  std::vector<float> note;
  std::vector<float> onset;
  std::vector<float> contour;
};

std::vector<overtone::core::NoteEvent> DecodeBasicPitchOutputs(
    const BasicPitchOutputs& out, const BasicPitchConfig& config = {},
    const std::string& instrument = "other");

class OnnxBasicPitchTranscriber : public overtone::core::Transcriber {
 public:
  explicit OnnxBasicPitchTranscriber(std::string model_path,
                                     BasicPitchConfig config = {});
  ~OnnxBasicPitchTranscriber() override;

  OnnxBasicPitchTranscriber(const OnnxBasicPitchTranscriber&) = delete;
  OnnxBasicPitchTranscriber& operator=(const OnnxBasicPitchTranscriber&) =
      delete;
  OnnxBasicPitchTranscriber(OnnxBasicPitchTranscriber&& other) noexcept;
  OnnxBasicPitchTranscriber& operator=(
      OnnxBasicPitchTranscriber&& other) noexcept;

  static bool IsAvailable();
  static std::string DetectExecutionProvider();
  static bool IsGpuAvailable();

  std::string Name() const override { return "BasicPitchONNX"; }
  std::string ActiveProvider() const;
  // Provider skipped or replaced on failure, or "none" when no fallback ran.
  std::string FallbackProvider() const;
  std::vector<overtone::core::NoteEvent> Transcribe(
      const overtone::core::AudioBuffer& audio,
      const std::string& instrument = "other") const override;
  std::vector<overtone::core::NoteEvent> TranscribeWithProgress(
      const overtone::core::AudioBuffer& audio,
      const std::string& instrument,
      const std::function<void(int done, int total)>& on_progress) const;

  const std::string& model_path() const { return model_path_; }
  const BasicPitchConfig& config() const { return config_; }

 private:
  struct Impl;

  std::string model_path_;
  BasicPitchConfig config_;
  mutable std::shared_ptr<Impl> impl_;
  mutable std::mutex impl_mutex_;
};

}  // namespace overtone::transcription

#endif  // OVT_TRANSCRIPTION_BASIC_PITCH_DECODER_H_

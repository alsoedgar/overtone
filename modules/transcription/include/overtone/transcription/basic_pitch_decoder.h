#ifndef OVT_TRANSCRIPTION_BASIC_PITCH_DECODER_H_
#define OVT_TRANSCRIPTION_BASIC_PITCH_DECODER_H_

#include "overtone/core/types.h"

#include <string>
#include <vector>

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

  static bool IsAvailable();

  std::string Name() const override { return "BasicPitchONNX"; }
  std::vector<overtone::core::NoteEvent> Transcribe(
      const overtone::core::AudioBuffer& audio,
      const std::string& instrument = "other") const override;

  const std::string& model_path() const { return model_path_; }
  const BasicPitchConfig& config() const { return config_; }

 private:
  std::string model_path_;
  BasicPitchConfig config_;
};

}  // namespace overtone::transcription

#endif  // OVT_TRANSCRIPTION_BASIC_PITCH_DECODER_H_

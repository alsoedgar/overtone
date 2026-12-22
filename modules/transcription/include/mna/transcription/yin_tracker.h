#ifndef MNA_TRANSCRIPTION_YIN_TRACKER_H_
#define MNA_TRANSCRIPTION_YIN_TRACKER_H_

#include "mna/core/types.h"
#include "mna/transcription/onset_detector.h"

#include <string>
#include <vector>

namespace mna::transcription {

struct YinConfig {
  int frame_size = 2048;
  int hop_size = 256;
  float min_hz = 65.0f;
  float max_hz = 1200.0f;
  float threshold = 0.15f;
  float min_rms = 0.01f;
};

struct PitchFrame {
  double time_sec = 0.0;
  double freq_hz = 0.0;
  float confidence = 0.0f;
  bool voiced = false;
};

// Monophonic pitch estimation following de Cheveigne & Kawahara (2002):
// difference function, cumulative mean normalized difference (CMNDF),
// absolute-threshold valley search, and parabolic lag interpolation.
std::vector<PitchFrame> EstimateYinPitch(const mna::core::AudioBuffer& audio,
                                         const YinConfig& config = {});

class YinTranscriber : public mna::core::Transcriber {
 public:
  struct Config {
    YinConfig yin{};
    OnsetConfig onset{};
    double min_note_duration_sec = 0.05;
    double pitch_change_semitones = 0.6;
    bool use_onsets = true;
    bool include_pitch_bends = true;
  };

  YinTranscriber();
  explicit YinTranscriber(Config config);

  std::string Name() const override { return "YIN"; }
  std::vector<mna::core::NoteEvent> Transcribe(
      const mna::core::AudioBuffer& audio,
      const std::string& instrument = "other") const override;

  const Config& config() const { return config_; }

 private:
  Config config_;
};

}  // namespace mna::transcription

#endif  // MNA_TRANSCRIPTION_YIN_TRACKER_H_

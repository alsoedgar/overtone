#ifndef OVT_TRANSCRIPTION_YIN_TRACKER_H_
#define OVT_TRANSCRIPTION_YIN_TRACKER_H_


#include <string>
#include <vector>

#include "overtone/core/types.h"
#include "overtone/transcription/onset_detector.h"

namespace overtone::transcription {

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
std::vector<PitchFrame> EstimateYinPitch(
    const overtone::core::AudioBuffer& audio, const YinConfig& config = {});

class YinTranscriber : public overtone::core::Transcriber {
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
  std::vector<overtone::core::NoteEvent> Transcribe(
      const overtone::core::AudioBuffer& audio,
      const std::string& instrument = "other") const override;

  const Config& config() const { return config_; }

 private:
  Config config_;
};

// Returns a YinTranscriber::Config tuned for bass fundamentals down to E1
// (41.2 Hz) through G4 (~392 Hz), using a 4096-sample window so lag search
// covers low B1/A1/E1 reliably at 44.1-48 kHz.
YinTranscriber::Config MakeBassYinConfig();

}  // namespace overtone::transcription

#endif  // OVT_TRANSCRIPTION_YIN_TRACKER_H_

#ifndef MNA_TRANSCRIPTION_POLYPHONIC_TRANSCRIBER_H_
#define MNA_TRANSCRIPTION_POLYPHONIC_TRANSCRIBER_H_

#include "mna/core/types.h"

#include <string>
#include <vector>

namespace mna::transcription {

struct PolyphonicConfig {
  int target_sample_rate = 22050;
  int fft_size = 4096;
  int hop_size = 512;
  int min_midi = 28;
  int max_midi = 96;
  int max_polyphony = 6;
  int num_harmonics = 5;
  float harmonic_decay = 0.65f;
  float salience_threshold = 0.18f;
  double min_note_sec = 0.07;
  bool use_onset_retrigger = true;
};

// Multi-pitch transcriber using iterative harmonic-summation salience with
// harmonic-template spectral peeling, temporal smoothing, and onset gating.
class PolyphonicTranscriber : public mna::core::Transcriber {
 public:
  PolyphonicTranscriber();
  explicit PolyphonicTranscriber(PolyphonicConfig config);

  std::string Name() const override { return "PolyphonicSalience"; }
  std::vector<mna::core::NoteEvent> Transcribe(
      const mna::core::AudioBuffer& audio,
      const std::string& instrument = "other") const override;

  const PolyphonicConfig& config() const { return config_; }

 private:
  PolyphonicConfig config_;
};

}  // namespace mna::transcription

#endif  // MNA_TRANSCRIPTION_POLYPHONIC_TRANSCRIBER_H_

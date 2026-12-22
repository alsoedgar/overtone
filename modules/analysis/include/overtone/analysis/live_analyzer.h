#ifndef OVT_ANALYSIS_LIVE_ANALYZER_H_
#define OVT_ANALYSIS_LIVE_ANALYZER_H_

#include "overtone/analysis/types.h"
#include "overtone/core/types.h"
#include "overtone/notation/chord_estimator.h"
#include "overtone/notation/quantizer.h"
#include "overtone/notation/tab_solver.h"

#include <cstdint>
#include <string>
#include <vector>

namespace overtone::analysis {

struct LiveAnalyzerConfig {
  std::string track_title = "Untitled";
  std::string separator_backend = "hpss";
  std::string separator_model_path;
  std::string transcriber_backend = "poly";
  std::string transcriber_model_path;
  std::string instrument = "guitar";
  double window_sec = 0.25;
  int fft_size = 2048;
  int display_bands = 48;
  int stem_bands = 24;
  int waveform_points = 96;
  int max_dominant_freqs = 8;
  int tab_window_ticks = 32;
  int tab_width_chars = 78;
  bool tab_use_ansi = false;
  bool auto_tuning_offset = true;
};

class LiveAnalyzer {
 public:
  LiveAnalyzer(overtone::core::AudioBuffer mix,
               LiveAnalyzerConfig config = {});

  AnalysisSnapshot AnalyzeFrame(double cursor_sec,
                                std::uint64_t frame_index = 0) const;

  const std::string& musicxml() const { return musicxml_; }
  const std::string& separator_name() const { return separator_name_; }
  const std::string& transcriber_name() const { return transcriber_name_; }
  const std::string& fallback_note() const { return fallback_note_; }
  double duration_sec() const { return duration_sec_; }
  double tempo_bpm() const { return beat_grid_.bpm; }
  const overtone::core::KeySignature& key() const { return key_; }
  const overtone::core::StemSet& stems() const { return stems_; }
  const overtone::notation::Tuning& tuning() const { return tuning_; }
  const std::vector<overtone::core::NoteEvent>& target_notes() const {
    return target_notes_;
  }
  const std::vector<overtone::notation::ChordEvent>& chords() const {
    return chords_;
  }
  const overtone::notation::QuantizedScore& score() const { return score_; }
  const std::vector<overtone::core::TabNote>& tab_notes() const {
    return tab_notes_;
  }

 private:
  int SecToTick(double time_sec) const;
  std::vector<float> ComputeLogBandSpectrumDb(
      const std::vector<float>& linear_mag, int sample_rate, int fft_size,
      float min_hz, float max_hz, int num_bands,
      std::vector<float>* out_centers) const;

  LiveAnalyzerConfig config_;
  overtone::core::AudioBuffer mix_mono_;
  overtone::core::StemSet stems_;
  overtone::core::StemSet stems_mono_;
  double duration_sec_ = 0.0;
  double reference_a4_hz_ = 440.0;
  double tuning_cents_offset_ = 0.0;
  std::string separator_name_;
  std::string transcriber_name_;
  std::string fallback_note_;
  overtone::core::BeatGrid beat_grid_;
  overtone::core::KeySignature key_;
  overtone::notation::Tuning tuning_;
  std::vector<overtone::core::NoteEvent> target_notes_;
  std::vector<overtone::notation::ChordEvent> chords_;
  overtone::notation::QuantizedScore score_;
  std::vector<overtone::core::TabNote> tab_notes_;
  int total_ticks_ = 0;
  std::string musicxml_;
  std::vector<float> window_hann_;
};

}  // namespace overtone::analysis

#endif  // OVT_ANALYSIS_LIVE_ANALYZER_H_

#ifndef OVT_ANALYSIS_LIVE_ANALYZER_H_
#define OVT_ANALYSIS_LIVE_ANALYZER_H_

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "overtone/analysis/types.h"
#include "overtone/core/types.h"
#include "overtone/notation/chord_estimator.h"
#include "overtone/notation/quantizer.h"
#include "overtone/notation/tab_solver.h"

namespace overtone::core {
class FftPlan;
}  // namespace overtone::core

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
  int hop_size = 512;
  int display_bands = 48;
  int stem_bands = 24;
  int waveform_points = 96;
  int max_dominant_freqs = 8;
  int tab_window_ticks = 32;
  int tab_width_chars = 78;
  bool tab_use_ansi = false;
  bool auto_tuning_offset = true;
  std::string separator_vocal_model_path;
  int separator_shifts = 0;
  float separator_overlap = 0.25f;
  bool separator_stereo_swap = false;
};

struct StemAcousticFeatures {
  float stem_rms = 0.0f;
  float mix_rms = 0.0f;
  float rms_ratio = 0.0f;
  float db_fs = -96.0f;
  double active_coverage = 0.0;
  float spectral_flatness = 0.0f;
  float in_band_ratio = 0.0f;
  float high_band_ratio = 0.0f;
  float crest_factor = 0.0f;
};

struct StemPresenceResult {
  bool present = false;
  float confidence = 0.0f;
};

// Extracts multi-cue acoustic features for a separated stem relative to mix.
StemAcousticFeatures ComputeStemAcousticFeatures(
    const overtone::core::AudioBuffer& stem,
    const overtone::core::AudioBuffer& mix_mono,
    const std::string& stem_name);

// Scores stem presence (bool + [0, 1] confidence) using multi-cue rules.
StemPresenceResult EvaluateStemPresence(const StemAcousticFeatures& feat,
                                        const std::string& stem_name,
                                        float other_rms = 0.0f);

// Computes the measure length in quantized score ticks matching the quantizer.
int ComputeMeasureTicks(int divisions,
                        const overtone::core::TimeSignature& time_signature);

class LiveAnalyzer {
 public:
  using ProgressCallback =
      std::function<void(int percent, const std::string& stage)>;

  explicit LiveAnalyzer(overtone::core::AudioBuffer mix,
                        LiveAnalyzerConfig config = {},
                        ProgressCallback on_progress = {});

  AnalysisSnapshot AnalyzeFrame(double cursor_sec,
                                std::uint64_t frame_index = 0) const;

  int SecToTick(double time_sec) const;
  double TickToSec(int tick) const;
  double BeatToSec(double beat) const;

  std::vector<overtone::core::NoteEvent> TabNotesToNoteEvents(
      const std::vector<overtone::core::TabNote>& tab_notes) const;

  void ApplyEditedNotes(
      std::vector<overtone::core::NoteEvent> notes,
      const std::vector<overtone::core::TabNote>* explicit_tabs = nullptr,
      bool resolve_tab = true);

  std::vector<std::uint8_t> RenderMidiBytes() const;

  const std::string& title() const { return config_.track_title; }
  const std::string& musicxml() const { return musicxml_; }
  const std::string& separator_name() const { return separator_name_; }
  const std::string& transcriber_name() const { return transcriber_name_; }
  const std::string& separator_provider() const { return separator_provider_; }
  const std::string& transcriber_provider() const {
    return transcriber_provider_;
  }
  const std::string& separator_fallback_from() const {
    return separator_fallback_from_;
  }
  const std::string& transcriber_fallback_from() const {
    return transcriber_fallback_from_;
  }
  // Reports only ONNX sessions, excluding built-in CPU algorithms.
  const std::string& active_onnx_provider() const {
    return active_onnx_provider_;
  }
  const std::string& fallback_note() const { return fallback_note_; }
  double duration_sec() const { return duration_sec_; }
  double tempo_bpm() const { return beat_grid_.bpm; }
  const LiveAnalyzerConfig& config() const { return config_; }
  const overtone::core::AudioBuffer& mix() const { return mix_; }
  const overtone::core::BeatGrid& beat_grid() const { return beat_grid_; }
  int total_ticks() const { return total_ticks_; }
  int max_fret() const { return tuning_.max_fret; }
  const overtone::core::KeySignature& key() const { return key_; }
  const overtone::core::StemSet& stems() const { return stems_; }
  const std::map<std::string, bool>& stem_presence() const {
    return stem_presence_;
  }
  const std::map<std::string, float>& stem_confidence() const {
    return stem_confidence_;
  }
  std::vector<std::string> detected_stems() const;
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
  const std::vector<VocalPhrase>& vocal_phrases() const {
    return vocal_phrases_;
  }

 private:
  void RebuildNotation(
      const std::vector<overtone::core::TabNote>* explicit_tabs,
      bool resolve_tab, bool audio_fallback,
      const ProgressCallback& on_progress = {});
  std::vector<float> ComputeLogBandSpectrumDb(
      const std::vector<float>& linear_mag, int sample_rate, int fft_size,
      float min_hz, float max_hz, int num_bands,
      std::vector<float>* out_centers) const;

  LiveAnalyzerConfig config_;
  overtone::core::AudioBuffer mix_;
  overtone::core::AudioBuffer mix_mono_;
  overtone::core::AudioBuffer harmonic_mono_;
  overtone::core::StemSet stems_;
  overtone::core::StemSet stems_mono_;
  std::map<std::string, bool> stem_presence_;
  std::map<std::string, float> stem_confidence_;
  double duration_sec_ = 0.0;
  double reference_a4_hz_ = 440.0;
  double tuning_cents_offset_ = 0.0;
  std::string separator_name_;
  std::string transcriber_name_;
  std::string separator_provider_ = "none";
  std::string transcriber_provider_ = "none";
  std::string separator_fallback_from_ = "none";
  std::string transcriber_fallback_from_ = "none";
  std::string active_onnx_provider_ = "none";
  std::string fallback_note_;
  overtone::core::BeatGrid beat_grid_;
  std::vector<double> sorted_beats_;
  overtone::core::KeySignature key_;
  overtone::notation::Tuning tuning_;
  std::vector<overtone::core::NoteEvent> target_notes_;
  std::vector<overtone::notation::ChordEvent> chords_;
  overtone::notation::QuantizedScore score_;
  std::vector<overtone::core::TabNote> tab_notes_;
  std::vector<VocalPhrase> vocal_phrases_;
  int total_ticks_ = 0;
  std::string musicxml_;
  std::vector<float> window_hann_;
  std::shared_ptr<const overtone::core::FftPlan> fft_plan_;
};

}  // namespace overtone::analysis

#endif  // OVT_ANALYSIS_LIVE_ANALYZER_H_

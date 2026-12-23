#ifndef OVT_ANALYSIS_TYPES_H_
#define OVT_ANALYSIS_TYPES_H_

#include <cstdint>
#include <string>
#include <vector>

#include "overtone/core/types.h"
#include "overtone/notation/chord_estimator.h"
#include "overtone/notation/quantizer.h"

namespace overtone::analysis {

struct StemMetrics {
  std::string name;
  float rms = 0.0f;
  float peak = 0.0f;
  float db_fs = -96.0f;
  float energy_ratio = 0.0f;
  bool detected = true;
  std::vector<float> spectrum_db;
};

struct DecompositionMetrics {
  std::string backend;
  float harmonic_rms = 0.0f;
  float percussive_rms = 0.0f;
  float noise_rms = 0.0f;
  float harmonic_ratio = 0.0f;
  float percussive_ratio = 0.0f;
  float noise_ratio = 0.0f;
  float spectral_flatness = 0.0f;
  std::vector<StemMetrics> stems;
};

struct DominantFrequency {
  double freq_hz = 0.0;
  double midi = 0.0;
  int nearest_midi = 60;
  std::string note_name;
  double cents_error = 0.0;
  float magnitude = 0.0f;
  float db_fs = -96.0f;
  int bin_index = 0;
};

struct ActiveNote {
  int midi_pitch = 60;
  std::string note_name;
  double freq_hz = 0.0;
  double start_sec = 0.0;
  double end_sec = 0.0;
  float velocity = 0.0f;
  float confidence = 0.0f;
  std::string instrument;
  bool is_active_now = false;
};

struct SpectrumFrame {
  int sample_rate = 16000;
  int fft_size = 2048;
  float min_hz = 40.0f;
  float max_hz = 8000.0f;
  std::vector<float> freq_hz;
  std::vector<float> fft_db;
};

struct NotationWindow {
  int divisions = 4;
  int beats_per_measure = 4;
  int beat_type = 4;
  int start_tick = 0;
  int playhead_tick = 0;
  int window_ticks = 32;
  int total_ticks = 0;
  std::string tuning_name;
  std::vector<int> open_midi;
  std::vector<overtone::notation::QuantizedNote> notes;
  std::vector<overtone::core::TabNote> tab_notes;
  std::string scrolling_ascii_tab;
};

struct VocalPhrase {
  double start_sec = 0.0;
  double end_sec = 0.0;
};

struct LyricLine {
  double time_sec = 0.0;
  double end_sec = 0.0;
  std::string text;
};

struct AnalysisSnapshot {
  std::uint64_t frame_index = 0;
  std::string track_title;
  std::string separator_name;
  std::string transcriber_name;
  double time_sec = 0.0;
  double total_duration_sec = 0.0;
  double reference_a4_hz = 440.0;
  double tuning_cents_offset = 0.0;
  std::vector<float> waveform_peaks;
  float rms = 0.0f;
  float peak = 0.0f;
  float db_fs = -96.0f;
  SpectrumFrame spectrum;
  DecompositionMetrics decomposition;
  std::vector<DominantFrequency> dominant_freqs;
  std::vector<ActiveNote> active_notes;
  overtone::notation::ChordEvent chord;
  double tempo_bpm = 120.0;
  overtone::core::KeySignature key;
  NotationWindow notation;
};

}  // namespace overtone::analysis

#endif  // OVT_ANALYSIS_TYPES_H_

#include "overtone/analysis/live_analyzer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "overtone/cnn_transcriber/cqt_cnn.h"
#include "overtone/core/dsp.h"
#include "overtone/notation/ascii_tab.h"
#include "overtone/notation/beat_tracker.h"
#include "overtone/notation/key_estimator.h"
#include "overtone/notation/musicxml_writer.h"
#include "overtone/separation/hpss_separator.h"
#include "overtone/separation/onnx_demucs_separator.h"
#include "overtone/spectral/peak_refinement.h"
#include "overtone/transcription/basic_pitch_decoder.h"
#include "overtone/transcription/midi_writer.h"
#include "overtone/transcription/polyphonic_transcriber.h"
#include "overtone/transcription/yin_tracker.h"
#include "overtone/unet_separator/spectral_unet.h"

namespace overtone::analysis {
namespace {

constexpr float kDbFloor = -96.0f;
constexpr float kStemPresenceRmsRatio = 0.07f;
constexpr float kStemPresenceMinDbFs = -40.0f;
constexpr float kStemPresenceFrameRatio = 0.08f;
constexpr double kStemPresenceMinCoverage = 0.08;
constexpr double kSparseStemMinCoverage = 0.03;
constexpr float kSparseStemMinDbFs = -36.0f;
constexpr float kSparseStemMinRmsRatio = 0.03f;
constexpr float kSparseStemMinBandRatio = 0.55f;
constexpr float kSparseStemMaxFlatness = 0.35f;
constexpr float kTonalStemMaxFlatness = 0.45f;
constexpr float kTonalStemMinBandRatio = 0.40f;
constexpr float kOtherStemMaxFlatness = 0.65f;
constexpr float kOtherStemMinBandRatio = 0.25f;
constexpr float kMinFlatnessFloor = 1e-12f;
constexpr double kMinTranscribedNoteSec = 0.035;
constexpr float kMinTranscribedConfidence = 0.18f;
constexpr int kVocalsMinMidi = 36;
constexpr int kVocalsMaxMidi = 96;

double SafeBpm(double bpm) {
  return (std::isfinite(bpm) && bpm > 1e-3) ? bpm : 120.0;
}

std::vector<double> SortedFiniteBeats(const std::vector<double>& beats_sec) {
  std::vector<double> sorted;
  sorted.reserve(beats_sec.size());
  for (double t : beats_sec) {
    if (std::isfinite(t)) sorted.push_back(t);
  }
  std::sort(sorted.begin(), sorted.end());
  return sorted;
}

// Piecewise-linear mapping matching modules/notation/src/quantizer.cpp.
double SecToBeatImpl(double time_sec, const std::vector<double>& beats_sec,
                     double bpm) {
  if (!std::isfinite(time_sec)) return 0.0;
  const double beat_dur = 60.0 / SafeBpm(bpm);
  if (beats_sec.empty()) return time_sec / beat_dur;
  if (beats_sec.size() == 1 || time_sec <= beats_sec.front()) {
    return (time_sec - beats_sec.front()) / beat_dur;
  }
  if (time_sec >= beats_sec.back()) {
    return static_cast<double>(beats_sec.size() - 1) +
           (time_sec - beats_sec.back()) / beat_dur;
  }

  const auto it =
      std::upper_bound(beats_sec.begin(), beats_sec.end(), time_sec);
  const std::size_t i =
      static_cast<std::size_t>(std::distance(beats_sec.begin(), it) - 1);
  const double seg = beats_sec[i + 1] - beats_sec[i];
  if (seg <= 1e-9) return static_cast<double>(i);
  return static_cast<double>(i) + (time_sec - beats_sec[i]) / seg;
}

std::vector<overtone::core::NoteEvent> SanitizeNotes(
    std::vector<overtone::core::NoteEvent> notes,
    const std::string& default_instrument,
    bool apply_clarity_filter = false,
    bool filter_confidence = false,
    bool filter_vocals_range = false) {
  std::vector<overtone::core::NoteEvent> clean;
  clean.reserve(notes.size());
  for (auto& n : notes) {
    if (!std::isfinite(n.start_sec) || !std::isfinite(n.end_sec)) continue;
    n.start_sec = std::max(0.0, n.start_sec);
    if (n.end_sec <= n.start_sec) continue;
    if (apply_clarity_filter &&
        (n.end_sec - n.start_sec) < kMinTranscribedNoteSec) {
      continue;
    }
    n.midi_pitch = std::clamp(n.midi_pitch, 0, 127);
    if (filter_vocals_range &&
        (n.midi_pitch < kVocalsMinMidi || n.midi_pitch > kVocalsMaxMidi)) {
      continue;
    }
    n.velocity = std::isfinite(n.velocity)
                     ? std::clamp(n.velocity, 0.0f, 1.0f)
                     : 0.8f;
    n.confidence = std::isfinite(n.confidence)
                       ? std::clamp(n.confidence, 0.0f, 1.0f)
                       : 1.0f;
    if (filter_confidence && n.confidence > 0.0f &&
        n.confidence < kMinTranscribedConfidence) {
      continue;
    }
    if (n.instrument.empty()) n.instrument = default_instrument;

    std::vector<overtone::core::PitchBendPoint> clean_bends;
    clean_bends.reserve(n.pitch_bends.size());
    for (const auto& pb : n.pitch_bends) {
      if (!std::isfinite(pb.time_sec) || !std::isfinite(pb.cents)) continue;
      clean_bends.push_back(overtone::core::PitchBendPoint{
          std::clamp(pb.time_sec, n.start_sec, n.end_sec), pb.cents});
    }
    n.pitch_bends = std::move(clean_bends);
    clean.push_back(std::move(n));
  }

  std::stable_sort(clean.begin(), clean.end(),
                   [](const overtone::core::NoteEvent& a,
                      const overtone::core::NoteEvent& b) {
                     if (a.start_sec != b.start_sec) {
                       return a.start_sec < b.start_sec;
                     }
                     return a.midi_pitch < b.midi_pitch;
                   });
  return clean;
}

std::vector<overtone::core::TabNote> SanitizeExplicitTabs(
    const std::vector<overtone::core::TabNote>& raw_tabs,
    const overtone::notation::Tuning& tuning) {
  const std::size_t num_strings = tuning.open_midi.size();
  // Last-write-wins deduplication keyed by (tick, string_number).
  std::map<std::pair<int, int>, overtone::core::TabNote> by_slot;
  for (const auto& raw_tn : raw_tabs) {
    if (raw_tn.string_number < 1 ||
        static_cast<std::size_t>(raw_tn.string_number) > num_strings) {
      continue;
    }
    if (raw_tn.fret < 0 || raw_tn.fret > tuning.max_fret) continue;
    if (raw_tn.tick < 0) continue;
    overtone::core::TabNote tn = raw_tn;
    tn.duration_ticks = std::max(1, tn.duration_ticks);
    tn.midi_pitch = std::clamp(
        tuning.open_midi[static_cast<std::size_t>(tn.string_number - 1)] +
            tn.fret,
        0, 127);
    tn.velocity = std::isfinite(tn.velocity)
                      ? std::clamp(tn.velocity, 0.0f, 1.0f)
                      : 0.8f;
    by_slot[{tn.tick, tn.string_number}] = tn;
  }

  std::vector<overtone::core::TabNote> out;
  out.reserve(by_slot.size());
  for (const auto& [slot, tn] : by_slot) {
    (void)slot;
    out.push_back(tn);
  }
  return out;
}

std::vector<overtone::core::TabNote> OverlayExplicitTabs(
    std::vector<overtone::core::TabNote> solved,
    const std::vector<overtone::core::TabNote>& raw_explicit,
    const overtone::notation::Tuning& tuning) {
  const auto explicit_tabs = SanitizeExplicitTabs(raw_explicit, tuning);
  if (explicit_tabs.empty() || solved.empty()) return solved;

  std::map<std::pair<int, int>, std::vector<std::size_t>> by_key;
  for (std::size_t i = 0; i < solved.size(); ++i) {
    by_key[{solved[i].tick, solved[i].midi_pitch}].push_back(i);
  }

  std::map<std::pair<int, int>, std::size_t> cursor;
  std::vector<bool> has_pending(solved.size(), false);
  std::vector<overtone::core::TabNote> pending_note(solved.size());

  for (const auto& exp : explicit_tabs) {
    const auto key = std::make_pair(exp.tick, exp.midi_pitch);
    auto it = by_key.find(key);
    if (it == by_key.end()) {
      for (int dt : {-1, 1}) {
        if (exp.tick + dt < 0) continue;
        it = by_key.find(std::make_pair(exp.tick + dt, exp.midi_pitch));
        if (it != by_key.end()) break;
      }
    }
    if (it == by_key.end()) continue;
    std::size_t& idx_pos = cursor[it->first];
    if (idx_pos >= it->second.size()) continue;
    const std::size_t solved_idx = it->second[idx_pos++];
    has_pending[solved_idx] = true;
    pending_note[solved_idx] = exp;
    pending_note[solved_idx].tick = solved[solved_idx].tick;
  }

  // Revert any override colliding on (tick, string_number) until a fixed point.
  std::set<std::pair<int, int>> occupied;
  for (std::size_t i = 0; i < solved.size(); ++i) {
    if (!has_pending[i]) {
      occupied.insert({solved[i].tick, solved[i].string_number});
    }
  }

  bool changed = true;
  while (changed) {
    changed = false;
    for (std::size_t i = 0; i < solved.size(); ++i) {
      if (!has_pending[i]) continue;
      const auto target_slot = std::make_pair(
          pending_note[i].tick, pending_note[i].string_number);
      if (occupied.find(target_slot) != occupied.end()) {
        has_pending[i] = false;
        occupied.insert({solved[i].tick, solved[i].string_number});
        changed = true;
      }
    }
  }

  for (std::size_t i = 0; i < solved.size(); ++i) {
    if (!has_pending[i]) continue;
    solved[i].string_number = pending_note[i].string_number;
    solved[i].fret = pending_note[i].fret;
    solved[i].midi_pitch = pending_note[i].midi_pitch;
  }
  std::stable_sort(solved.begin(), solved.end(),
                   [](const overtone::core::TabNote& a,
                      const overtone::core::TabNote& b) {
                     if (a.tick != b.tick) return a.tick < b.tick;
                     return a.string_number < b.string_number;
                   });
  return solved;
}

float LinearToDbFs(float v) {
  if (!std::isfinite(v) || v <= 1e-5f) return kDbFloor;
  return std::max(kDbFloor, 20.0f * std::log10(v));
}

overtone::notation::Tuning ResolveTuning(const std::string& instrument) {
  if (instrument == "guitar" || instrument == "vocals" ||
      instrument == "piano" || instrument == "full" || instrument == "all") {
    return overtone::notation::GuitarStandardTuning();
  }
  if (instrument == "dropd") return overtone::notation::GuitarDropDTuning();
  if (instrument == "bass") return overtone::notation::BassStandardTuning();
  if (instrument == "ukulele") {
    return overtone::notation::UkuleleStandardTuning();
  }
  throw std::invalid_argument(
      "Unknown instrument: " + instrument +
      " (expected guitar, dropd, bass, ukulele, vocals, piano, or full)");
}

std::unique_ptr<overtone::core::Separator> MakeSeparator(
    const std::string& backend, const std::string& model_path,
    const LiveAnalyzerConfig& config) {
  if (backend == "hpss") {
    return std::make_unique<overtone::separation::HpssSeparator>();
  }
  if (backend == "unet") {
    if (model_path.empty()) {
      throw std::invalid_argument(
          "UNet separator requires a model path (--sep-model)");
    }
    return std::make_unique<overtone::unet_separator::UNetSeparator>(
        model_path);
  }
  if (backend == "onnx") {
    if (!overtone::separation::OnnxDemucsSeparator::IsAvailable()) {
      throw std::runtime_error(
          "ONNX separator is disabled; rebuild with "
          "-DOVERTONE_USE_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=<path>");
    }
    if (model_path.empty()) {
      throw std::invalid_argument(
          "ONNX separator requires a model path (--sep-model)");
    }
    overtone::separation::DemucsConfig demucs_cfg;
    demucs_cfg.shifts = std::max(0, config.separator_shifts);
    demucs_cfg.overlap = std::clamp(config.separator_overlap, 0.0f, 0.9f);
    demucs_cfg.stereo_swap_tta = config.separator_stereo_swap;
    demucs_cfg.vocal_specialist_model_path =
        config.separator_vocal_model_path;
    return std::make_unique<overtone::separation::OnnxDemucsSeparator>(
        model_path, demucs_cfg);
  }
  throw std::invalid_argument("Unknown separator backend: " + backend +
                              " (expected hpss, unet, or onnx)");
}

std::unique_ptr<overtone::core::Transcriber> MakeTranscriber(
    const std::string& backend, const std::string& model_path) {
  if (backend == "yin") {
    return std::make_unique<overtone::transcription::YinTranscriber>();
  }
  if (backend == "poly") {
    return std::make_unique<overtone::transcription::PolyphonicTranscriber>();
  }
  if (backend == "cnn") {
    if (model_path.empty()) {
      throw std::invalid_argument(
          "CNN transcriber requires a model path (--transcribe-model)");
    }
    return std::make_unique<overtone::cnn_transcriber::CqtCnnTranscriber>(
        model_path);
  }
  if (backend == "onnx") {
    if (!overtone::transcription::OnnxBasicPitchTranscriber::IsAvailable()) {
      throw std::runtime_error(
          "ONNX transcriber is disabled; rebuild with "
          "-DOVERTONE_USE_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=<path>");
    }
    if (model_path.empty()) {
      throw std::invalid_argument(
          "ONNX transcriber requires a model path (--transcribe-model)");
    }
    return std::make_unique<overtone::transcription::OnnxBasicPitchTranscriber>(
        model_path);
  }
  throw std::invalid_argument("Unknown transcriber backend: " + backend +
                              " (expected yin, poly, cnn, or onnx)");
}

const overtone::core::AudioBuffer& MonoView(
    const overtone::core::AudioBuffer& raw,
    const overtone::core::AudioBuffer& converted) {
  return (raw.empty() || raw.channels == 1) ? raw : converted;
}

void StoreMonoIfMultiChannel(const overtone::core::AudioBuffer& raw,
                             overtone::core::AudioBuffer* dst) {
  if (raw.empty() || raw.channels == 1) {
    *dst = {};
  } else {
    *dst = raw.ToMono();
  }
}

struct LogBandTable {
  int sample_rate = 0;
  int fft_size = 0;
  float min_hz = 0.0f;
  float max_hz = 0.0f;
  int num_bands = 0;
  std::size_t mag_size = 0;
  std::vector<int> k0;
  std::vector<int> k1;
  std::vector<float> centers;
};

const LogBandTable& GetLogBandTable(int sample_rate, int fft_size,
                                    float min_hz, float max_hz, int num_bands,
                                    std::size_t mag_size) {
  thread_local std::vector<LogBandTable> cache;
  for (const auto& t : cache) {
    if (t.sample_rate == sample_rate && t.fft_size == fft_size &&
        t.min_hz == min_hz && t.max_hz == max_hz &&
        t.num_bands == num_bands && t.mag_size == mag_size) {
      return t;
    }
  }
  if (cache.size() >= 16) cache.erase(cache.begin());
  LogBandTable tbl;
  tbl.sample_rate = sample_rate;
  tbl.fft_size = fft_size;
  tbl.min_hz = min_hz;
  tbl.max_hz = max_hz;
  tbl.num_bands = num_bands;
  tbl.mag_size = mag_size;
  tbl.k0.resize(static_cast<std::size_t>(num_bands));
  tbl.k1.resize(static_cast<std::size_t>(num_bands));
  tbl.centers.resize(static_cast<std::size_t>(num_bands));

  const double nyquist = 0.5 * static_cast<double>(sample_rate);
  const double f_lo = std::max(20.0, static_cast<double>(min_hz));
  const double f_hi =
      std::max(f_lo + 1.0, std::min(nyquist, static_cast<double>(max_hz)));
  const double log_ratio = std::log(f_hi / f_lo);
  const double bin_hz =
      static_cast<double>(sample_rate) / static_cast<double>(fft_size);
  const int max_bin = static_cast<int>(mag_size) - 1;
  for (int i = 0; i < num_bands; ++i) {
    const double t0 = static_cast<double>(i) / static_cast<double>(num_bands);
    const double t1 =
        static_cast<double>(i + 1) / static_cast<double>(num_bands);
    const double b_f0 = f_lo * std::exp(t0 * log_ratio);
    const double b_f1 = f_lo * std::exp(t1 * log_ratio);
    tbl.centers[static_cast<std::size_t>(i)] =
        static_cast<float>(std::sqrt(b_f0 * b_f1));
    const int lo =
        std::clamp(static_cast<int>(std::floor(b_f0 / bin_hz)), 1, max_bin);
    const int hi =
        std::clamp(static_cast<int>(std::ceil(b_f1 / bin_hz)), lo, max_bin);
    tbl.k0[static_cast<std::size_t>(i)] = lo;
    tbl.k1[static_cast<std::size_t>(i)] = hi;
  }
  cache.push_back(std::move(tbl));
  return cache.back();
}

struct AnalyzerTimingIndex {
  std::weak_ptr<const overtone::core::FftPlan> owner;
  double max_note_dur_sec = 0.0;
  int max_tab_dur_ticks = 0;
  bool tabs_sorted = false;
};

std::mutex& TimingIndexMutex() {
  static std::mutex mu;
  return mu;
}

std::vector<AnalyzerTimingIndex>& TimingIndices() {
  static std::vector<AnalyzerTimingIndex> entries;
  return entries;
}

void UpdateTimingIndex(
    const std::shared_ptr<const overtone::core::FftPlan>& owner,
    const std::vector<overtone::core::NoteEvent>& notes,
    const std::vector<overtone::core::TabNote>& tabs) {
  if (!owner) return;
  double max_note_dur = 0.0;
  for (const auto& n : notes) {
    max_note_dur = std::max(max_note_dur, n.end_sec - n.start_sec);
  }
  int max_tab_dur = 0;
  bool sorted = true;
  int prev_tick = std::numeric_limits<int>::min();
  for (const auto& tn : tabs) {
    if (tn.tick < prev_tick) sorted = false;
    prev_tick = tn.tick;
    max_tab_dur = std::max(max_tab_dur, tn.duration_ticks);
  }

  std::lock_guard<std::mutex> lock(TimingIndexMutex());
  auto& entries = TimingIndices();
  entries.erase(
      std::remove_if(entries.begin(), entries.end(),
                     [](const AnalyzerTimingIndex& e) {
                       return e.owner.expired();
                     }),
      entries.end());
  for (auto& e : entries) {
    if (e.owner.lock() == owner) {
      e.max_note_dur_sec = max_note_dur;
      e.max_tab_dur_ticks = max_tab_dur;
      e.tabs_sorted = sorted;
      return;
    }
  }
  entries.push_back(AnalyzerTimingIndex{owner, max_note_dur, max_tab_dur,
                                        sorted});
}

bool LookupTimingIndex(
    const std::shared_ptr<const overtone::core::FftPlan>& owner,
    double* out_max_note_dur, int* out_max_tab_dur, bool* out_tabs_sorted) {
  if (!owner) return false;
  std::lock_guard<std::mutex> lock(TimingIndexMutex());
  for (const auto& e : TimingIndices()) {
    if (e.owner.lock() == owner) {
      *out_max_note_dur = e.max_note_dur_sec;
      *out_max_tab_dur = e.max_tab_dur_ticks;
      *out_tabs_sorted = e.tabs_sorted;
      return true;
    }
  }
  return false;
}

double ComputeActiveFrameCoverage(const overtone::core::AudioBuffer& stem,
                                  const overtone::core::AudioBuffer& mix_mono,
                                  float mix_rms) {
  if (stem.empty() || mix_mono.empty() || mix_mono.sample_rate <= 0 ||
      mix_rms <= 1e-6f) {
    return 0.0;
  }
  const std::size_t total =
      std::min(stem.samples.size(), mix_mono.samples.size());
  if (total == 0) return 0.0;
  const std::size_t frame_len = std::clamp<std::size_t>(
      static_cast<std::size_t>(
          std::llround(0.05 * static_cast<double>(mix_mono.sample_rate))),
      1, total);
  const float frame_thresh = kStemPresenceFrameRatio * mix_rms;
  std::size_t active_mix_frames = 0;
  std::size_t active_stem_frames = 0;
  for (std::size_t lo = 0; lo < total; lo += frame_len) {
    const std::size_t hi = std::min(total, lo + frame_len);
    double mix_sq = 0.0;
    double stem_sq = 0.0;
    for (std::size_t i = lo; i < hi; ++i) {
      const double ms = static_cast<double>(mix_mono.samples[i]);
      const double ss = static_cast<double>(stem.samples[i]);
      mix_sq += ms * ms;
      stem_sq += ss * ss;
    }
    const double inv_n =
        1.0 / static_cast<double>(std::max<std::size_t>(1, hi - lo));
    const float mr = static_cast<float>(std::sqrt(mix_sq * inv_n));
    if (mr < frame_thresh || LinearToDbFs(mr) <= kStemPresenceMinDbFs) continue;
    ++active_mix_frames;
    const float sr_rms = static_cast<float>(std::sqrt(stem_sq * inv_n));
    if (sr_rms >= frame_thresh && LinearToDbFs(sr_rms) > kStemPresenceMinDbFs) {
      ++active_stem_frames;
    }
  }
  if (active_mix_frames == 0) return 0.0;
  return static_cast<double>(active_stem_frames) /
         static_cast<double>(active_mix_frames);
}

overtone::core::AudioBuffer BuildHarmonicAudio(
    const overtone::core::AudioBuffer& vocals_mono,
    const overtone::core::AudioBuffer& bass_mono,
    const overtone::core::AudioBuffer& other_mono,
    const overtone::core::AudioBuffer& guitar_mono,
    const overtone::core::AudioBuffer& piano_mono,
    const overtone::core::AudioBuffer& mix_mono) {
  std::vector<const overtone::core::AudioBuffer*> harm_stems;
  if (!vocals_mono.empty()) harm_stems.push_back(&vocals_mono);
  if (!bass_mono.empty()) harm_stems.push_back(&bass_mono);
  if (!other_mono.empty()) harm_stems.push_back(&other_mono);
  if (!guitar_mono.empty()) harm_stems.push_back(&guitar_mono);
  if (!piano_mono.empty()) harm_stems.push_back(&piano_mono);
  if (harm_stems.empty()) return mix_mono;

  overtone::core::AudioBuffer out;
  out.sample_rate = mix_mono.sample_rate;
  out.channels = 1;
  out.samples.assign(mix_mono.samples.size(), 0.0f);
  if (out.samples.empty()) return mix_mono;

  for (const auto* stem : harm_stems) {
    const std::size_t n = std::min(out.samples.size(), stem->samples.size());
    for (std::size_t i = 0; i < n; ++i) {
      out.samples[i] += stem->samples[i];
    }
  }
  if (out.Rms() <= 1e-6f) return mix_mono;
  return out;
}

void SliceWindow(const overtone::core::AudioBuffer& mono, double center_sec,
                 std::size_t win_frames, std::vector<float>& out) {
  out.assign(win_frames, 0.0f);
  if (mono.empty() || mono.sample_rate <= 0 || win_frames == 0) return;

  const std::ptrdiff_t center_idx =
      static_cast<std::ptrdiff_t>(std::llround(center_sec * mono.sample_rate));
  const std::ptrdiff_t start_idx =
      center_idx - static_cast<std::ptrdiff_t>(win_frames / 2);
  const std::ptrdiff_t total = static_cast<std::ptrdiff_t>(mono.num_frames());

  for (std::size_t i = 0; i < win_frames; ++i) {
    const std::ptrdiff_t src = start_idx + static_cast<std::ptrdiff_t>(i);
    if (src >= 0 && src < total) {
      out[i] = mono.samples[static_cast<std::size_t>(src)];
    }
  }
}

void ComputeRmsAndPeak(const std::vector<float>& samples, float* out_rms,
                       float* out_peak) {
  if (samples.empty()) {
    *out_rms = 0.0f;
    *out_peak = 0.0f;
    return;
  }
  double sq = 0.0;
  float peak = 0.0f;
  for (float s : samples) {
    const float a = std::abs(s);
    if (a > peak) peak = a;
    sq += static_cast<double>(s) * static_cast<double>(s);
  }
  *out_rms = static_cast<float>(
      std::sqrt(sq / static_cast<double>(samples.size())));
  *out_peak = peak;
}

std::vector<float> DownsampleWaveform(const std::vector<float>& samples,
                                      int points) {
  if (points <= 0 || samples.empty()) return {};
  std::vector<float> peaks(static_cast<std::size_t>(points), 0.0f);
  const double step =
      static_cast<double>(samples.size()) / static_cast<double>(points);
  for (int i = 0; i < points; ++i) {
    const std::size_t lo = static_cast<std::size_t>(std::min<double>(
        static_cast<double>(samples.size() - 1), std::floor(i * step)));
    const std::size_t hi = std::max(
        lo + 1,
        static_cast<std::size_t>(std::min<double>(
            static_cast<double>(samples.size()), std::ceil((i + 1) * step))));
    float best = 0.0f;
    float best_abs = -1.0f;
    for (std::size_t j = lo; j < hi; ++j) {
      const float a = std::abs(samples[j]);
      if (a > best_abs) {
        best_abs = a;
        best = samples[j];
      }
    }
    peaks[static_cast<std::size_t>(i)] = best;
  }
  return peaks;
}

float ComputeFlatness(const std::vector<float>& mag) {
  if (mag.size() <= 1) return 0.0f;
  double log_sum = 0.0;
  double arith_sum = 0.0;
  std::size_t count = 0;
  // Use linear magnitude to stay consistent with HpssSeparator diagnostics.
  for (std::size_t i = 1; i < mag.size(); ++i) {
    const double m = static_cast<double>(mag[i]);
    log_sum += std::log(std::max(m, static_cast<double>(kMinFlatnessFloor)));
    arith_sum += m;
    ++count;
  }
  if (count == 0 || arith_sum <= static_cast<double>(kMinFlatnessFloor)) {
    return 0.0f;
  }
  const double geom = std::exp(log_sum / static_cast<double>(count));
  const double arith = arith_sum / static_cast<double>(count);
  return std::clamp(static_cast<float>(geom / arith), 0.0f, 1.0f);
}

void ComputeWindowFftMag(const std::vector<float>& win_samples,
                         const std::vector<float>& hann,
                         const overtone::core::FftPlan& plan,
                         std::vector<float>& windowed,
                         std::vector<std::complex<float>>& bins,
                         std::vector<float>& out_mag) {
  const std::size_t n = plan.size();
  windowed.assign(n, 0.0f);
  const std::size_t copy_n = std::min(win_samples.size(), n);
  for (std::size_t i = 0; i < copy_n; ++i) {
    windowed[i] = win_samples[i] * hann[i];
  }

  bins.resize(n / 2 + 1);
  plan.ExecuteReal(windowed.data(), bins.data());

  const float norm =
      2.0f / static_cast<float>(std::max<std::size_t>(1, copy_n));
  out_mag.resize(n / 2 + 1);
  for (std::size_t k = 0; k < out_mag.size(); ++k) {
    out_mag[k] = std::abs(bins[k]) * norm;
  }
}

void EmitProgress(const LiveAnalyzer::ProgressCallback& cb, std::mutex* mu,
                  int percent, const std::string& stage) {
  if (!cb) return;
  const int clamped = std::clamp(percent, 0, 100);
  if (mu != nullptr) {
    std::lock_guard<std::mutex> lock(*mu);
    cb(clamped, stage);
  } else {
    cb(clamped, stage);
  }
}

double ComputeTuningOffsetCents(const overtone::core::AudioBuffer& mix_mono) {
  if (mix_mono.empty() || mix_mono.sample_rate <= 0) return 0.0;
  constexpr double kMaxTuningWindowSec = 30.0;
  overtone::core::AudioBuffer slice = mix_mono;
  const double dur = mix_mono.duration_sec();
  if (dur > kMaxTuningWindowSec) {
    const double start = std::max(0.0, 0.5 * (dur - kMaxTuningWindowSec));
    slice = mix_mono.Slice(start, start + kMaxTuningWindowSec);
  }
  if (slice.empty()) return 0.0;
  const int fft_sz = std::min(
      4096, static_cast<int>(overtone::core::NextPowerOfTwo(
                std::max<std::size_t>(512, slice.num_frames()))));
  const auto spec = overtone::core::Stft(
      slice, fft_sz, 512, overtone::core::WindowType::kHann);
  if (spec.fft_size < 512) return 0.0;
  return overtone::spectral::EstimateTuningCentsOffset(spec);
}

std::vector<VocalPhrase> DetectVocalPhrases(
    const overtone::core::AudioBuffer& vocals) {
  if (vocals.empty() || vocals.sample_rate <= 0) return {};
  constexpr double kFrameSec = 0.05;
  constexpr double kMinPhraseSec = 0.35;
  constexpr double kMergeGapSec = 0.35;

  const std::size_t frame_len = std::max<std::size_t>(
      1, static_cast<std::size_t>(std::llround(
             kFrameSec * static_cast<double>(vocals.sample_rate))));
  const std::size_t total_samples = vocals.samples.size();
  const std::size_t num_frames = (total_samples + frame_len - 1) / frame_len;
  if (num_frames == 0) return {};

  std::vector<float> rms(num_frames, 0.0f);
  float peak_rms = 0.0f;
  for (std::size_t f = 0; f < num_frames; ++f) {
    const std::size_t lo = f * frame_len;
    const std::size_t hi = std::min(total_samples, lo + frame_len);
    double sq = 0.0;
    for (std::size_t i = lo; i < hi; ++i) {
      const double s = static_cast<double>(vocals.samples[i]);
      sq += s * s;
    }
    const float r = static_cast<float>(
        std::sqrt(sq / static_cast<double>(std::max<std::size_t>(1, hi - lo))));
    rms[f] = r;
    if (r > peak_rms) peak_rms = r;
  }
  if (!std::isfinite(peak_rms) || peak_rms < 1e-4f) return {};

  std::vector<float> sorted_rms = rms;
  const std::size_t mid = sorted_rms.size() / 2;
  std::nth_element(sorted_rms.begin(),
                   sorted_rms.begin() + static_cast<std::ptrdiff_t>(mid),
                   sorted_rms.end());
  const float median_rms = sorted_rms[mid];

  float threshold =
      std::max(0.008f, std::max(median_rms * 1.8f, peak_rms * 0.14f));
  if (threshold > peak_rms * 0.85f) {
    threshold = peak_rms * 0.5f;
  }

  const double frame_dur =
      static_cast<double>(frame_len) / static_cast<double>(vocals.sample_rate);
  std::vector<VocalPhrase> raw;
  bool in_phrase = false;
  double start_sec = 0.0;
  for (std::size_t f = 0; f < num_frames; ++f) {
    const bool active = rms[f] >= threshold;
    if (active && !in_phrase) {
      in_phrase = true;
      start_sec = static_cast<double>(f) * frame_dur;
    } else if (!active && in_phrase) {
      in_phrase = false;
      raw.push_back(VocalPhrase{start_sec, static_cast<double>(f) * frame_dur});
    }
  }
  if (in_phrase) {
    raw.push_back(VocalPhrase{start_sec, vocals.duration_sec()});
  }
  if (raw.empty()) return {};

  std::vector<VocalPhrase> merged;
  merged.push_back(raw.front());
  for (std::size_t i = 1; i < raw.size(); ++i) {
    if (raw[i].start_sec - merged.back().end_sec < kMergeGapSec) {
      merged.back().end_sec = std::max(merged.back().end_sec, raw[i].end_sec);
    } else {
      merged.push_back(raw[i]);
    }
  }

  std::vector<VocalPhrase> out;
  for (const auto& p : merged) {
    if (p.end_sec - p.start_sec >= kMinPhraseSec) {
      out.push_back(p);
    }
  }
  return out;
}

void StemFrequencyBand(const std::string& stem_name, double nyquist,
                       double* out_lo_hz, double* out_hi_hz) {
  if (stem_name == "bass") {
    *out_lo_hz = 35.0;
    *out_hi_hz = std::min(nyquist, 320.0);
  } else if (stem_name == "vocals") {
    *out_lo_hz = 160.0;
    *out_hi_hz = std::min(nyquist, 4500.0);
  } else if (stem_name == "guitar") {
    *out_lo_hz = 80.0;
    *out_hi_hz = std::min(nyquist, 5000.0);
  } else if (stem_name == "piano") {
    *out_lo_hz = 50.0;
    *out_hi_hz = std::min(nyquist, 6500.0);
  } else if (stem_name == "drums") {
    *out_lo_hz = 40.0;
    *out_hi_hz = nyquist;
  } else {
    *out_lo_hz = 50.0;
    *out_hi_hz = std::min(nyquist, 7500.0);
  }
}

float UnitClamp(float v) {
  return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f;
}

}  // namespace

StemAcousticFeatures ComputeStemAcousticFeatures(
    const overtone::core::AudioBuffer& stem,
    const overtone::core::AudioBuffer& mix_mono,
    const std::string& stem_name) {
  StemAcousticFeatures feat;
  if (stem.empty() || mix_mono.empty() || mix_mono.sample_rate <= 0) {
    return feat;
  }
  overtone::core::AudioBuffer stem_owned;
  if (stem.channels > 1) stem_owned = stem.ToMono();
  const overtone::core::AudioBuffer& s_mono =
      (stem.channels > 1) ? stem_owned : stem;
  overtone::core::AudioBuffer mix_owned;
  if (mix_mono.channels > 1) mix_owned = mix_mono.ToMono();
  const overtone::core::AudioBuffer& m_mono =
      (mix_mono.channels > 1) ? mix_owned : mix_mono;

  feat.stem_rms = s_mono.Rms();
  feat.mix_rms = m_mono.Rms();
  feat.db_fs = LinearToDbFs(feat.stem_rms);
  if (feat.stem_rms <= 1e-6f || feat.mix_rms <= 1e-6f) {
    return feat;
  }
  feat.rms_ratio = feat.stem_rms / feat.mix_rms;
  feat.active_coverage =
      ComputeActiveFrameCoverage(s_mono, m_mono, feat.mix_rms);

  const std::size_t total = s_mono.samples.size();
  const int sr = m_mono.sample_rate;
  const std::size_t crest_len = std::clamp<std::size_t>(
      static_cast<std::size_t>(std::llround(0.025 * static_cast<double>(sr))),
      std::min<std::size_t>(64, total), total);
  std::vector<float> frame_rms;
  frame_rms.reserve((total + crest_len - 1) / crest_len);
  float peak_frame_rms = 0.0f;
  for (std::size_t lo = 0; lo < total; lo += crest_len) {
    const std::size_t hi = std::min(total, lo + crest_len);
    double sq = 0.0;
    for (std::size_t i = lo; i < hi; ++i) {
      const double v = static_cast<double>(s_mono.samples[i]);
      sq += v * v;
    }
    const float r = static_cast<float>(
        std::sqrt(sq / static_cast<double>(std::max<std::size_t>(1, hi - lo))));
    frame_rms.push_back(r);
    if (r > peak_frame_rms) peak_frame_rms = r;
  }
  if (!frame_rms.empty()) {
    std::vector<float> sorted = frame_rms;
    const std::size_t mid = sorted.size() / 2;
    std::nth_element(sorted.begin(),
                     sorted.begin() + static_cast<std::ptrdiff_t>(mid),
                     sorted.end());
    const float median_rms = sorted[mid];
    feat.crest_factor = peak_frame_rms / std::max(median_rms, 1e-4f);
  }

  const std::size_t fft_n = (sr >= 32000) ? 2048u : 1024u;
  const std::size_t hop_n = fft_n / 2u;
  const std::size_t num_frames =
      (total > fft_n) ? (1u + (total - fft_n) / hop_n) : 1u;
  constexpr std::size_t kMaxAnalyzedFrames = 256u;
  const std::size_t stride =
      std::max<std::size_t>(1u, num_frames / kMaxAnalyzedFrames);

  const auto hann = overtone::core::MakeWindow(
      static_cast<int>(fft_n), overtone::core::WindowType::kHann, true);
  overtone::core::FftPlan plan(fft_n);
  std::vector<float> windowed(fft_n, 0.0f);
  std::vector<std::complex<float>> bins(fft_n / 2u + 1u);
  std::vector<float> mag(fft_n / 2u + 1u);

  const double nyquist = 0.5 * static_cast<double>(sr);
  double band_lo_hz = 40.0;
  double band_hi_hz = nyquist;
  StemFrequencyBand(stem_name, nyquist, &band_lo_hz, &band_hi_hz);
  const double bin_hz = static_cast<double>(sr) / static_cast<double>(fft_n);
  const std::size_t max_bin = bins.size() - 1u;
  const std::size_t lo_bin = std::clamp<std::size_t>(
      static_cast<std::size_t>(std::floor(band_lo_hz / bin_hz)), 1u, max_bin);
  const std::size_t hi_bin = std::clamp<std::size_t>(
      static_cast<std::size_t>(std::ceil(band_hi_hz / bin_hz)), lo_bin,
      max_bin);
  const std::size_t high_bin = std::clamp<std::size_t>(
      static_cast<std::size_t>(std::floor(2000.0 / bin_hz)), 1u, max_bin);

  const float active_floor = std::max(1e-5f, 0.12f * peak_frame_rms);
  double sum_flatness = 0.0;
  double sum_in_band = 0.0;
  double sum_high_band = 0.0;
  std::size_t used_frames = 0;

  for (std::size_t f = 0; f < num_frames; f += stride) {
    const std::size_t start = f * hop_n;
    const std::size_t copy_n =
        (start < total) ? std::min(fft_n, total - start) : 0u;
    if (copy_n == 0u) continue;
    double sq = 0.0;
    for (std::size_t i = 0; i < copy_n; ++i) {
      const float sample = s_mono.samples[start + i];
      sq += static_cast<double>(sample) * static_cast<double>(sample);
      windowed[i] = sample * hann[i];
    }
    if (copy_n < fft_n) {
      std::fill(windowed.begin() + static_cast<std::ptrdiff_t>(copy_n),
                windowed.end(), 0.0f);
    }
    const float fr_rms =
        static_cast<float>(std::sqrt(sq / static_cast<double>(copy_n)));
    if (fr_rms < active_floor || LinearToDbFs(fr_rms) <= -52.0f) continue;

    plan.ExecuteReal(windowed.data(), bins.data());
    double total_pow = 0.0;
    double in_band_pow = 0.0;
    double high_pow = 0.0;
    mag[0] = std::abs(bins[0]);
    for (std::size_t k = 1; k < bins.size(); ++k) {
      const float re = bins[k].real();
      const float im = bins[k].imag();
      const double p = static_cast<double>(re) * re +
                       static_cast<double>(im) * im;
      mag[k] = static_cast<float>(std::sqrt(p));
      total_pow += p;
      if (k >= lo_bin && k <= hi_bin) in_band_pow += p;
      if (k >= high_bin) high_pow += p;
    }
    if (total_pow <= 1e-18) continue;
    sum_flatness += static_cast<double>(ComputeFlatness(mag));
    sum_in_band += in_band_pow / total_pow;
    sum_high_band += high_pow / total_pow;
    ++used_frames;
  }

  if (used_frames > 0) {
    const double inv = 1.0 / static_cast<double>(used_frames);
    feat.spectral_flatness = UnitClamp(static_cast<float>(sum_flatness * inv));
    feat.in_band_ratio = UnitClamp(static_cast<float>(sum_in_band * inv));
    feat.high_band_ratio = UnitClamp(static_cast<float>(sum_high_band * inv));
  }
  return feat;
}

StemPresenceResult EvaluateStemPresence(const StemAcousticFeatures& feat,
                                        const std::string& stem_name,
                                        float other_rms) {
  StemPresenceResult res;
  if (feat.stem_rms <= 1e-6f || feat.mix_rms <= 1e-6f ||
      feat.db_fs <= -55.0f) {
    return res;
  }

  const float s_db = UnitClamp((feat.db_fs + 44.0f) / 24.0f);
  const float s_rms = UnitClamp((feat.rms_ratio - 0.04f) / 0.26f);
  const float s_cov = UnitClamp(static_cast<float>(feat.active_coverage) /
                                0.25f);

  if (stem_name == "drums") {
    const float s_crest = UnitClamp((feat.crest_factor - 1.3f) / 3.5f);
    const float s_high = UnitClamp(feat.high_band_ratio / 0.30f);
    const float s_dcov = UnitClamp(static_cast<float>(feat.active_coverage) /
                                   0.20f);
    float conf = 0.25f * s_db + 0.15f * s_rms + 0.35f * s_crest +
                 0.15f * s_high + 0.10f * s_dcov;
    const bool energy_ok =
        (feat.rms_ratio >= 0.05f) && (feat.db_fs > -42.0f);
    const bool transient_ok =
        (feat.crest_factor >= 2.2f && feat.active_coverage >= 0.02) ||
        (feat.active_coverage >= kStemPresenceMinCoverage &&
         feat.crest_factor >= 1.6f);
    res.present = energy_ok && transient_ok;
    if (!res.present) conf = std::min(conf, 0.25f);
    res.confidence = UnitClamp(conf);
    return res;
  }

  const bool is_other = (stem_name == "other");
  const float s_band = UnitClamp((feat.in_band_ratio - 0.25f) / 0.55f);
  const float s_tone = UnitClamp((0.55f - feat.spectral_flatness) / 0.45f);
  float conf = 0.25f * s_db + 0.15f * s_rms + 0.15f * s_cov +
               0.20f * s_band + 0.25f * s_tone;

  // Cross-stem dominance check for 6-stem guitar/piano leakage.
  if ((stem_name == "guitar" || stem_name == "piano") && other_rms > 1e-6f &&
      feat.stem_rms < 0.15f * other_rms &&
      (feat.spectral_flatness > 0.30f || feat.in_band_ratio < 0.45f)) {
    res.present = false;
    res.confidence = UnitClamp(std::min(conf, 0.20f));
    return res;
  }

  const float max_flatness =
      is_other ? kOtherStemMaxFlatness : kTonalStemMaxFlatness;
  const float min_band =
      is_other ? kOtherStemMinBandRatio : kTonalStemMinBandRatio;

  const bool dense_present =
      (feat.rms_ratio >= kStemPresenceRmsRatio) &&
      (feat.db_fs > kStemPresenceMinDbFs) &&
      (feat.active_coverage >= kStemPresenceMinCoverage) &&
      (feat.spectral_flatness <= max_flatness) &&
      (feat.in_band_ratio >= min_band);

  const bool sparse_clean_present =
      !is_other && (feat.active_coverage >= kSparseStemMinCoverage) &&
      (feat.rms_ratio >= kSparseStemMinRmsRatio) &&
      (feat.db_fs > kSparseStemMinDbFs) &&
      (feat.in_band_ratio >= kSparseStemMinBandRatio) &&
      (feat.spectral_flatness <= kSparseStemMaxFlatness);

  res.present = dense_present || sparse_clean_present;
  if (sparse_clean_present) {
    const float sparse_conf = 0.35f * s_db + 0.30f * s_band + 0.35f * s_tone;
    conf = std::max(conf, sparse_conf);
  }
  if (!res.present && (feat.spectral_flatness > max_flatness ||
                       feat.in_band_ratio < min_band)) {
    conf = std::min(conf, 0.25f * s_tone);
  } else if (!res.present) {
    conf = std::min(conf, 0.45f);
  }
  res.confidence = UnitClamp(conf);
  return res;
}

int ComputeMeasureTicks(int divisions,
                        const overtone::core::TimeSignature& time_signature) {
  const int safe_div = std::max(1, divisions);
  const int safe_num = std::max(1, time_signature.numerator);
  const int safe_den = std::max(1, time_signature.denominator);
  return std::max(
      1, static_cast<int>(std::llround(
             static_cast<double>(safe_num) * 4.0 *
             static_cast<double>(safe_div) / static_cast<double>(safe_den))));
}

LiveAnalyzer::LiveAnalyzer(overtone::core::AudioBuffer mix,
                           LiveAnalyzerConfig config,
                           ProgressCallback on_progress)
    : config_(std::move(config)),
      mix_(std::move(mix)),
      tuning_(ResolveTuning(config_.instrument)) {
  std::mutex progress_mu;
  EmitProgress(on_progress, &progress_mu, 5, "Preparing audio buffer...");
  if (config_.fft_size <= 0 ||
      !overtone::core::IsPowerOfTwo(
          static_cast<std::size_t>(config_.fft_size))) {
    config_.fft_size = 2048;
  }
  if (config_.hop_size <= 0) config_.hop_size = 512;
  if (config_.display_bands < 8) config_.display_bands = 8;
  if (config_.stem_bands < 4) config_.stem_bands = 4;
  if (config_.waveform_points < 16) config_.waveform_points = 16;
  if (config_.window_sec <= 0.02) config_.window_sec = 0.25;

  for (float& s : mix_.samples) {
    if (!std::isfinite(s)) s = 0.0f;
  }
  duration_sec_ = mix_.duration_sec();
  StoreMonoIfMultiChannel(mix_, &mix_mono_);
  const overtone::core::AudioBuffer& mix_mono = MonoView(mix_, mix_mono_);
  window_hann_ = overtone::core::MakeWindow(
      config_.fft_size, overtone::core::WindowType::kHann, true);
  fft_plan_ = std::make_shared<overtone::core::FftPlan>(
      static_cast<std::size_t>(config_.fft_size));

  if (!mix_mono.empty() && mix_mono.sample_rate > 0) {
    auto separator = MakeSeparator(config_.separator_backend,
                                   config_.separator_model_path, config_);
    separator_name_ = separator->Name();
    auto* onnx_sep =
        dynamic_cast<overtone::separation::OnnxDemucsSeparator*>(
            separator.get());

    EmitProgress(on_progress, &progress_mu, 12,
                 "Separating stems (" + separator_name_ + ")...");

    const bool run_parallel =
        mix_mono.duration_sec() > 1.0 && config_.auto_tuning_offset;
    std::future<double> tuning_fut;
    if (run_parallel) {
      tuning_fut = std::async(std::launch::async, [&mix_mono]() {
        return ComputeTuningOffsetCents(mix_mono);
      });
    }

    if (onnx_sep != nullptr && on_progress) {
      stems_ = onnx_sep->SeparateWithProgress(
          mix_, [&on_progress, &progress_mu](int done, int total) {
            const double frac =
                (total > 0) ? std::clamp(static_cast<double>(done) /
                                             static_cast<double>(total),
                                         0.0, 1.0)
                            : 0.0;
            const int pct = 14 + static_cast<int>(std::llround(frac * 50.0));
            std::string stage = "Separating stems (";
            if (total > 0) {
              stage += std::to_string(done) + "/" + std::to_string(total) +
                       " chunks)";
            } else {
              stage += "ONNX)";
            }
            EmitProgress(on_progress, &progress_mu, pct, stage);
          });
    } else {
      stems_ = separator->Separate(mix_);
    }
    if (onnx_sep != nullptr) {
      separator_provider_ = onnx_sep->ActiveProvider();
      separator_fallback_from_ = onnx_sep->FallbackProvider();
      active_onnx_provider_ = separator_provider_;
    } else {
      separator_provider_ = "CPU";
    }

    if (tuning_fut.valid()) {
      tuning_cents_offset_ = tuning_fut.get();
      reference_a4_hz_ =
          440.0 * std::pow(2.0, tuning_cents_offset_ / 1200.0);
    } else if (config_.auto_tuning_offset) {
      tuning_cents_offset_ = ComputeTuningOffsetCents(mix_mono);
      reference_a4_hz_ =
          440.0 * std::pow(2.0, tuning_cents_offset_ / 1200.0);
    }

    StoreMonoIfMultiChannel(stems_.vocals, &stems_mono_.vocals);
    StoreMonoIfMultiChannel(stems_.bass, &stems_mono_.bass);
    StoreMonoIfMultiChannel(stems_.drums, &stems_mono_.drums);
    StoreMonoIfMultiChannel(stems_.other, &stems_mono_.other);
    if (!stems_.guitar.empty()) {
      StoreMonoIfMultiChannel(stems_.guitar, &stems_mono_.guitar);
    }
    if (!stems_.piano.empty()) {
      StoreMonoIfMultiChannel(stems_.piano, &stems_mono_.piano);
    }

    const auto& vocals_mono = MonoView(stems_.vocals, stems_mono_.vocals);
    const auto& bass_mono = MonoView(stems_.bass, stems_mono_.bass);
    const auto& drums_mono = MonoView(stems_.drums, stems_mono_.drums);
    const auto& other_mono = MonoView(stems_.other, stems_mono_.other);
    const auto& guitar_mono = MonoView(stems_.guitar, stems_mono_.guitar);
    const auto& piano_mono = MonoView(stems_.piano, stems_mono_.piano);

    harmonic_mono_ = BuildHarmonicAudio(
        vocals_mono, bass_mono, other_mono, guitar_mono, piano_mono, mix_mono);

    const float mix_rms = mix_mono.Rms();
    const float other_rms = other_mono.empty() ? 0.0f : other_mono.Rms();
    auto evaluate_stem = [&](const std::string& name,
                             const overtone::core::AudioBuffer& buf) {
      const auto feats = ComputeStemAcousticFeatures(buf, mix_mono, name);
      const auto res = EvaluateStemPresence(feats, name, other_rms);
      stem_presence_[name] = res.present;
      stem_confidence_[name] = res.confidence;
    };
    stem_presence_.clear();
    stem_confidence_.clear();
    evaluate_stem("vocals", vocals_mono);
    evaluate_stem("bass", bass_mono);
    evaluate_stem("drums", drums_mono);
    evaluate_stem("other", other_mono);
    if (!guitar_mono.empty()) {
      evaluate_stem("guitar", guitar_mono);
    }
    if (!piano_mono.empty()) {
      evaluate_stem("piano", piano_mono);
    }

    // Track beats once, using drum-weighted audio when drums are prominent.
    if (stem_presence_["drums"] && !drums_mono.empty() &&
        mix_rms > 1e-6f && drums_mono.Rms() >= 0.25f * mix_rms) {
      overtone::core::AudioBuffer beat_mix;
      beat_mix.sample_rate = mix_mono.sample_rate;
      beat_mix.channels = 1;
      const std::size_t n =
          std::min(drums_mono.samples.size(), harmonic_mono_.samples.size());
      beat_mix.samples.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        beat_mix.samples[i] =
            drums_mono.samples[i] + 0.5f * harmonic_mono_.samples[i];
      }
      beat_grid_ = overtone::notation::TrackBeats(beat_mix);
    } else {
      beat_grid_ = overtone::notation::TrackBeats(mix_mono);
    }

    sorted_beats_ = SortedFiniteBeats(beat_grid_.beats_sec);

    EmitProgress(on_progress, &progress_mu, 68, "Detecting vocal phrases...");
    vocal_phrases_ = DetectVocalPhrases(vocals_mono);

    auto transcriber = MakeTranscriber(config_.transcriber_backend,
                                       config_.transcriber_model_path);
    transcriber_name_ = transcriber->Name();
    auto* onnx_tr =
        dynamic_cast<overtone::transcription::OnnxBasicPitchTranscriber*>(
            transcriber.get());

    EmitProgress(on_progress, &progress_mu, 72,
                 "Transcribing notes (" + transcriber_name_ + ")...");

    auto run_transcribe = [&](const overtone::core::AudioBuffer& buf,
                              const std::string& inst, int base_pct,
                              int end_pct) {
      if (onnx_tr != nullptr && on_progress) {
        return onnx_tr->TranscribeWithProgress(
            buf, inst,
            [&on_progress, &progress_mu, base_pct, end_pct, &inst](int done,
                                                                   int total) {
              const double frac =
                  (total > 0) ? std::clamp(static_cast<double>(done) /
                                               static_cast<double>(total),
                                           0.0, 1.0)
                              : 0.0;
              const double span = static_cast<double>(end_pct - base_pct);
              const int pct =
                  base_pct + static_cast<int>(std::llround(frac * span));
              std::string stage = "Transcribing " + inst;
              if (total > 0) {
                stage += " (" + std::to_string(done) + "/" +
                         std::to_string(total) + ")";
              }
              EmitProgress(on_progress, &progress_mu, pct, stage);
            });
      }
      return transcriber->Transcribe(buf, inst);
    };

    auto is_present = [this](const std::string& name) {
      const auto it = stem_presence_.find(name);
      return it != stem_presence_.end() && it->second;
    };
    const bool other_usable = is_present("other");
    const bool guitar_usable = is_present("guitar");
    const bool piano_usable = is_present("piano");
    const bool bass_usable = is_present("bass");
    const bool vocals_usable = is_present("vocals");

    auto merge_notes = [](std::vector<overtone::core::NoteEvent>* dst,
                          std::vector<overtone::core::NoteEvent> src,
                          const std::string& inst_tag) {
      for (auto& ev : src) {
        if (!inst_tag.empty()) ev.instrument = inst_tag;
        dst->push_back(std::move(ev));
      }
    };
    auto dedup_notes = [](std::vector<overtone::core::NoteEvent>* notes) {
      std::sort(notes->begin(), notes->end(),
                [](const auto& a, const auto& b) {
                  if (a.start_sec != b.start_sec) {
                    return a.start_sec < b.start_sec;
                  }
                  if (a.midi_pitch != b.midi_pitch) {
                    return a.midi_pitch < b.midi_pitch;
                  }
                  return a.instrument < b.instrument;
                });
      std::vector<overtone::core::NoteEvent> out;
      out.reserve(notes->size());
      for (auto& n : *notes) {
        bool dup = false;
        for (auto it = out.rbegin(); it != out.rend(); ++it) {
          const double dt = n.start_sec - it->start_sec;
          if (dt > 0.05) break;
          const int pitch_diff = std::abs(it->midi_pitch - n.midi_pitch);
          const bool same_inst = (it->instrument == n.instrument);
          if (pitch_diff == 0) {
            if (n.velocity > it->velocity) *it = std::move(n);
            dup = true;
            break;
          }
          // Deduplicate weak adjacent-semitone bleed across different stems.
          if (!same_inst && pitch_diff == 1 && dt <= 0.03) {
            if (n.velocity < 0.55f * it->velocity) {
              dup = true;
              break;
            }
            if (it->velocity < 0.55f * n.velocity) {
              *it = std::move(n);
              dup = true;
              break;
            }
          }
        }
        if (!dup) out.push_back(std::move(n));
      }
      *notes = std::move(out);
    };

    const auto bass_yin_cfg = overtone::transcription::MakeBassYinConfig();

    // Transcribe isolated target stem(s) first, falling back lazily.
    if (config_.instrument == "full" || config_.instrument == "all") {
      int step_count = 0;
      if (guitar_usable) ++step_count;
      if (piano_usable) ++step_count;
      if (other_usable) ++step_count;
      if (vocals_usable) ++step_count;
      if (bass_usable && config_.transcriber_backend == "onnx") ++step_count;
      int step_idx = 0;
      auto next_range = [&]() -> std::pair<int, int> {
        if (step_count <= 0) return {72, 90};
        const int lo = 72 + (18 * step_idx) / step_count;
        const int hi = 72 + (18 * (step_idx + 1)) / step_count;
        ++step_idx;
        return {lo, hi};
      };
      if (guitar_usable) {
        const auto [lo, hi] = next_range();
        merge_notes(&target_notes_,
                    run_transcribe(stems_.guitar, "guitar", lo, hi), "guitar");
      }
      if (piano_usable) {
        const auto [lo, hi] = next_range();
        merge_notes(&target_notes_,
                    run_transcribe(stems_.piano, "piano", lo, hi), "piano");
      }
      if (other_usable) {
        const auto [lo, hi] = next_range();
        merge_notes(&target_notes_,
                    run_transcribe(stems_.other, "other", lo, hi), "other");
      }
      if (vocals_usable) {
        const auto [lo, hi] = next_range();
        merge_notes(&target_notes_,
                    run_transcribe(stems_.vocals, "vocals", lo, hi), "vocals");
      }
      if (bass_usable) {
        if (config_.transcriber_backend == "onnx") {
          const auto [lo, hi] = next_range();
          merge_notes(&target_notes_,
                      run_transcribe(stems_.bass, "bass", lo, hi), "bass");
        } else {
          merge_notes(
              &target_notes_,
              overtone::transcription::YinTranscriber(bass_yin_cfg)
                  .Transcribe(stems_.bass, "bass"),
              "bass");
        }
      }
      dedup_notes(&target_notes_);
    } else if (config_.instrument == "bass") {
      target_notes_ =
          (config_.transcriber_backend == "onnx")
              ? run_transcribe(stems_.bass, "bass", 72, 90)
              : overtone::transcription::YinTranscriber(bass_yin_cfg)
                    .Transcribe(stems_.bass, "bass");
    } else if (config_.instrument == "vocals") {
      target_notes_ = run_transcribe(stems_.vocals, "vocals", 72, 90);
    } else if (config_.instrument == "piano" && piano_usable) {
      target_notes_ = run_transcribe(stems_.piano, "piano", 72, 90);
    } else if ((config_.instrument == "guitar" ||
                config_.instrument == "dropd" ||
                config_.instrument == "ukulele") &&
               guitar_usable) {
      target_notes_ =
          run_transcribe(stems_.guitar, config_.instrument, 72, 90);
    }
    if (target_notes_.empty() && other_usable) {
      target_notes_ =
          run_transcribe(stems_.other, config_.instrument, 72, 90);
      if (!target_notes_.empty() &&
          (config_.instrument == "piano" || config_.instrument == "guitar" ||
           config_.instrument == "dropd" || config_.instrument == "ukulele")) {
        fallback_note_ = "other";
      }
    }
    if (target_notes_.empty()) {
      const bool allow_vocal_fallback =
          vocals_usable ||
          (config_.instrument != "full" && config_.instrument != "all");
      const auto vocal_notes =
          allow_vocal_fallback
              ? run_transcribe(stems_.vocals, "vocals", 80, 86)
              : std::vector<overtone::core::NoteEvent>{};
      if (!vocal_notes.empty()) {
        target_notes_ = vocal_notes;
        fallback_note_ = "vocals";
      } else if (mix_rms > 1e-6f) {
        target_notes_ = run_transcribe(mix_, config_.instrument, 86, 90);
        fallback_note_ = "mix";
      }
    }
    // Read the final session after all stems. A device can fail partway
    // through a track, and the two models may end up on different devices.
    if (onnx_tr != nullptr) {
      transcriber_provider_ = onnx_tr->ActiveProvider();
      transcriber_fallback_from_ = onnx_tr->FallbackProvider();
      if (active_onnx_provider_ == "none") {
        active_onnx_provider_ = transcriber_provider_;
      } else if (transcriber_provider_ != "none" &&
                 transcriber_provider_ != active_onnx_provider_) {
        active_onnx_provider_ = "mixed";
      }
    } else {
      transcriber_provider_ = "CPU";
    }

    EmitProgress(on_progress, &progress_mu, 92,
                 "Quantizing score & solving tabs...");
    RebuildNotation(nullptr, /*resolve_tab=*/true, /*audio_fallback=*/true,
                    on_progress);
  } else {
    stem_presence_ = {
        {"vocals", false},
        {"bass", false},
        {"drums", false},
        {"other", false},
    };
    stem_confidence_ = {
        {"vocals", 0.0f},
        {"bass", 0.0f},
        {"drums", 0.0f},
        {"other", 0.0f},
    };
  }
  EmitProgress(on_progress, &progress_mu, 100, "Complete");
}

std::vector<std::string> LiveAnalyzer::detected_stems() const {
  static constexpr std::array<const char*, 6> kOrder = {
      "vocals", "guitar", "piano", "bass", "drums", "other"};
  std::vector<std::string> out;
  for (const char* name : kOrder) {
    const auto it = stem_presence_.find(name);
    if (it != stem_presence_.end() && it->second) {
      out.emplace_back(name);
    }
  }
  return out;
}

void LiveAnalyzer::RebuildNotation(
    const std::vector<overtone::core::TabNote>* explicit_tabs,
    bool resolve_tab, bool audio_fallback,
    const ProgressCallback& on_progress) {
  const bool filter_conf = audio_fallback &&
                           (config_.transcriber_backend == "poly" ||
                            config_.transcriber_backend == "onnx");
  const bool filter_vocals =
      audio_fallback && (config_.instrument == "vocals");
  target_notes_ = SanitizeNotes(std::move(target_notes_), config_.instrument,
                                audio_fallback, filter_conf, filter_vocals);

  const overtone::core::AudioBuffer& mix_mono = MonoView(mix_, mix_mono_);
  const overtone::core::AudioBuffer& harm_audio =
      (!harmonic_mono_.empty() && harmonic_mono_.sample_rate > 0)
          ? harmonic_mono_
          : mix_mono;

  if (target_notes_.empty()) {
    key_ = (audio_fallback && !harm_audio.empty() && harm_audio.sample_rate > 0)
               ? overtone::notation::EstimateKeyFromAudio(harm_audio,
                                                          reference_a4_hz_)
               : overtone::core::KeySignature{};
  } else {
    key_ = overtone::notation::EstimateKey(target_notes_);
  }

  overtone::notation::ChordEstimatorConfig chord_cfg;
  chord_cfg.reference_a4_hz = reference_a4_hz_;
  const bool prefer_harmonic_chords =
      audio_fallback && fallback_note_ == "other" &&
      !harm_audio.empty() && harm_audio.sample_rate > 0;
  // An existing timeline is stale after editing pitches or note lengths.
  chords_.clear();
  if (prefer_harmonic_chords) {
    chords_ = overtone::notation::EstimateChordsFromAudio(
        harm_audio, beat_grid_, chord_cfg);
  }
  if (chords_.empty() && target_notes_.size() >= 3) {
    chords_ = overtone::notation::EstimateChords(
        target_notes_, beat_grid_, chord_cfg);
  }
  if (chords_.empty() && audio_fallback && !harm_audio.empty() &&
      harm_audio.sample_rate > 0) {
    chords_ = overtone::notation::EstimateChordsFromAudio(
        harm_audio, beat_grid_, chord_cfg);
  }

  score_ = overtone::notation::QuantizeNotes(target_notes_, beat_grid_, key_);

  if (explicit_tabs == nullptr) {
    if (resolve_tab) {
      tab_notes_ = overtone::notation::SolveTablature(score_, tuning_);
    } else {
      tab_notes_.clear();
    }
  } else if (resolve_tab) {
    tab_notes_ = OverlayExplicitTabs(
        overtone::notation::SolveTablature(score_, tuning_), *explicit_tabs,
        tuning_);
  } else {
    tab_notes_ = SanitizeExplicitTabs(*explicit_tabs, tuning_);
  }

  const int measure_ticks =
      ComputeMeasureTicks(score_.divisions, score_.time_signature);
  total_ticks_ = static_cast<int>(score_.measures.size()) * measure_ticks;
  for (const auto& tn : tab_notes_) {
    const std::int64_t end_ll = static_cast<std::int64_t>(tn.tick) +
                                static_cast<std::int64_t>(tn.duration_ticks);
    const int end_tick = static_cast<int>(
        std::min<std::int64_t>(end_ll, std::numeric_limits<int>::max()));
    total_ticks_ = std::max(total_ticks_, end_tick);
  }

  UpdateTimingIndex(fft_plan_, target_notes_, tab_notes_);

  overtone::notation::MusicXmlOptions xml_opts;
  xml_opts.title = config_.track_title;
  xml_opts.part_name = tuning_.name;
  xml_opts.include_tab = true;
  xml_opts.tuning = tuning_;
  xml_opts.include_chords = !chords_.empty();
  xml_opts.chords = chords_;
  xml_opts.beats_sec = sorted_beats_;
  EmitProgress(on_progress, nullptr, 97, "Rendering MusicXML...");
  musicxml_ =
      overtone::notation::RenderMusicXml(score_, tab_notes_, xml_opts);
}

int LiveAnalyzer::SecToTick(double time_sec) const {
  if (!std::isfinite(time_sec) || time_sec <= 0.0) return 0;
  const double beats = SecToBeatImpl(time_sec, sorted_beats_, beat_grid_.bpm);
  if (!std::isfinite(beats) || beats <= 0.0) return 0;
  const int divisions = std::max(1, score_.divisions);
  const double raw_ticks = beats * static_cast<double>(divisions);
  if (!std::isfinite(raw_ticks) || raw_ticks <= 0.0) return 0;
  if (raw_ticks >= static_cast<double>(std::numeric_limits<int>::max())) {
    return std::numeric_limits<int>::max();
  }
  return std::max(0, static_cast<int>(std::llround(raw_ticks)));
}

double LiveAnalyzer::BeatToSec(double beat) const {
  if (!std::isfinite(beat)) return 0.0;
  const double beat_dur = 60.0 / SafeBpm(beat_grid_.bpm);
  if (sorted_beats_.empty()) {
    return std::max(0.0, beat * beat_dur);
  }
  if (sorted_beats_.size() == 1 || beat <= 0.0) {
    return std::max(0.0, sorted_beats_.front() + beat * beat_dur);
  }
  const double last_idx = static_cast<double>(sorted_beats_.size() - 1);
  if (beat >= last_idx) {
    return std::max(0.0, sorted_beats_.back() + (beat - last_idx) * beat_dur);
  }
  const std::size_t idx = static_cast<std::size_t>(std::floor(beat));
  const double frac = beat - static_cast<double>(idx);
  const double seg = sorted_beats_[idx + 1] - sorted_beats_[idx];
  return std::max(0.0, sorted_beats_[idx] + frac * seg);
}

double LiveAnalyzer::TickToSec(int tick) const {
  const int safe_tick = std::max(0, tick);
  const int divisions = std::max(1, score_.divisions);
  return BeatToSec(static_cast<double>(safe_tick) /
                   static_cast<double>(divisions));
}

std::vector<overtone::core::NoteEvent> LiveAnalyzer::TabNotesToNoteEvents(
    const std::vector<overtone::core::TabNote>& tab_notes) const {
  std::vector<overtone::core::NoteEvent> out;
  out.reserve(tab_notes.size());
  const std::size_t num_strings = tuning_.open_midi.size();
  for (const auto& tn : tab_notes) {
    if (tn.string_number < 1 ||
        static_cast<std::size_t>(tn.string_number) > num_strings) {
      continue;
    }
    if (tn.fret < 0 || tn.fret > tuning_.max_fret) continue;
    const int safe_tick = std::max(0, tn.tick);
    const std::int64_t end_tick_ll =
        static_cast<std::int64_t>(safe_tick) +
        static_cast<std::int64_t>(std::max(1, tn.duration_ticks));
    const int end_tick = static_cast<int>(
        std::min<std::int64_t>(end_tick_ll, std::numeric_limits<int>::max()));

    overtone::core::NoteEvent ne;
    ne.start_sec = TickToSec(safe_tick);
    ne.end_sec = TickToSec(end_tick);
    ne.midi_pitch = std::clamp(
        tuning_.open_midi[static_cast<std::size_t>(tn.string_number - 1)] +
            tn.fret,
        0, 127);
    ne.velocity = std::isfinite(tn.velocity)
                      ? std::clamp(tn.velocity, 0.0f, 1.0f)
                      : 0.8f;
    ne.confidence = 1.0f;
    ne.instrument = config_.instrument;
    out.push_back(std::move(ne));
  }
  return out;
}

void LiveAnalyzer::ApplyEditedNotes(
    std::vector<overtone::core::NoteEvent> notes,
    const std::vector<overtone::core::TabNote>* explicit_tabs,
    bool resolve_tab) {
  target_notes_ = std::move(notes);
  fallback_note_ = "edited";
  RebuildNotation(explicit_tabs, resolve_tab, /*audio_fallback=*/false);
}

std::vector<std::uint8_t> LiveAnalyzer::RenderMidiBytes() const {
  overtone::transcription::MidiWriteOptions opts;
  opts.bpm = SafeBpm(beat_grid_.bpm);
  opts.use_instrument_programs = true;
  return overtone::transcription::RenderMidiBytes(target_notes_, opts);
}

std::vector<float> LiveAnalyzer::ComputeLogBandSpectrumDb(
    const std::vector<float>& linear_mag, int sample_rate, int fft_size,
    float min_hz, float max_hz, int num_bands,
    std::vector<float>* out_centers) const {
  std::vector<float> db(static_cast<std::size_t>(num_bands), kDbFloor);
  if (out_centers) {
    out_centers->assign(static_cast<std::size_t>(num_bands), 0.0f);
  }
  if (linear_mag.size() <= 1 || sample_rate <= 0 || fft_size <= 0 ||
      num_bands <= 0) {
    return db;
  }

  const LogBandTable& tbl = GetLogBandTable(sample_rate, fft_size, min_hz,
                                            max_hz, num_bands,
                                            linear_mag.size());
  if (out_centers) *out_centers = tbl.centers;
  for (int i = 0; i < num_bands; ++i) {
    const int k0 = tbl.k0[static_cast<std::size_t>(i)];
    const int k1 = tbl.k1[static_cast<std::size_t>(i)];
    float peak = 0.0f;
    for (int k = k0; k <= k1; ++k) {
      peak = std::max(peak, linear_mag[static_cast<std::size_t>(k)]);
    }
    db[static_cast<std::size_t>(i)] = LinearToDbFs(peak);
  }
  return db;
}

AnalysisSnapshot LiveAnalyzer::AnalyzeFrame(double cursor_sec,
                                            std::uint64_t frame_index) const {
  AnalysisSnapshot snap;
  snap.frame_index = frame_index;
  snap.track_title = config_.track_title;
  snap.separator_name = separator_name_;
  snap.transcriber_name = transcriber_name_;
  snap.total_duration_sec = duration_sec_;
  snap.time_sec = std::clamp(cursor_sec, 0.0, duration_sec_);
  snap.reference_a4_hz = reference_a4_hz_;
  snap.tuning_cents_offset = tuning_cents_offset_;
  snap.tempo_bpm = beat_grid_.bpm;
  snap.key = key_;

  const overtone::core::AudioBuffer& mix_mono = MonoView(mix_, mix_mono_);
  const std::size_t fft_n = static_cast<std::size_t>(config_.fft_size);
  thread_local std::vector<float> win_mix;
  thread_local std::vector<float> mag_mix;
  thread_local std::vector<float> fft_windowed;
  thread_local std::vector<std::complex<float>> fft_bins;
  SliceWindow(mix_mono, snap.time_sec, fft_n, win_mix);
  ComputeRmsAndPeak(win_mix, &snap.rms, &snap.peak);
  snap.db_fs = LinearToDbFs(snap.rms);
  snap.waveform_peaks = DownsampleWaveform(win_mix, config_.waveform_points);

  ComputeWindowFftMag(win_mix, window_hann_, *fft_plan_, fft_windowed,
                      fft_bins, mag_mix);

  snap.spectrum.sample_rate =
      mix_mono.sample_rate > 0 ? mix_mono.sample_rate : 16000;
  snap.spectrum.fft_size = config_.fft_size;
  snap.spectrum.min_hz = 40.0f;
  snap.spectrum.max_hz =
      static_cast<float>(std::min(8000.0, 0.5 * snap.spectrum.sample_rate));
  snap.spectrum.fft_db = ComputeLogBandSpectrumDb(
      mag_mix, snap.spectrum.sample_rate, config_.fft_size,
      snap.spectrum.min_hz, snap.spectrum.max_hz, config_.display_bands,
      &snap.spectrum.freq_hz);

  // Stage 2: live stem energy & spectral decomposition (4-stem or 6-stem).
  const auto& vocals_mono = MonoView(stems_.vocals, stems_mono_.vocals);
  const auto& bass_mono = MonoView(stems_.bass, stems_mono_.bass);
  const auto& drums_mono = MonoView(stems_.drums, stems_mono_.drums);
  const auto& other_mono = MonoView(stems_.other, stems_mono_.other);
  const auto& guitar_mono = MonoView(stems_.guitar, stems_mono_.guitar);
  const auto& piano_mono = MonoView(stems_.piano, stems_mono_.piano);
  std::vector<std::pair<const char*, const overtone::core::AudioBuffer*>>
      stem_list = {
          {"vocals", &vocals_mono},
          {"bass", &bass_mono},
          {"drums", &drums_mono},
          {"other", &other_mono},
      };
  if (!guitar_mono.empty()) {
    stem_list.emplace_back("guitar", &guitar_mono);
  }
  if (!piano_mono.empty()) {
    stem_list.emplace_back("piano", &piano_mono);
  }
  snap.decomposition.backend = config_.separator_backend;
  snap.decomposition.spectral_flatness = ComputeFlatness(mag_mix);

  std::vector<float> stem_sq(stem_list.size(), 0.0f);
  float total_stem_sq = 0.0f;
  thread_local std::vector<float> win_stem;
  thread_local std::vector<float> mag_stem;
  for (std::size_t i = 0; i < stem_list.size(); ++i) {
    StemMetrics sm;
    sm.name = stem_list[i].first;
    SliceWindow(*stem_list[i].second, snap.time_sec, fft_n, win_stem);
    ComputeRmsAndPeak(win_stem, &sm.rms, &sm.peak);
    sm.db_fs = LinearToDbFs(sm.rms);
    const auto pres_it = stem_presence_.find(sm.name);
    if (pres_it != stem_presence_.end()) {
      sm.detected = pres_it->second;
    } else {
      sm.detected = (snap.rms > 1e-6f) &&
                    (sm.rms >= kStemPresenceRmsRatio * snap.rms) &&
                    (sm.db_fs > kStemPresenceMinDbFs);
    }
    ComputeWindowFftMag(win_stem, window_hann_, *fft_plan_, fft_windowed,
                        fft_bins, mag_stem);
    sm.spectrum_db = ComputeLogBandSpectrumDb(
        mag_stem, snap.spectrum.sample_rate, config_.fft_size,
        snap.spectrum.min_hz, snap.spectrum.max_hz, config_.stem_bands,
        nullptr);
    stem_sq[i] = sm.rms * sm.rms;
    total_stem_sq += stem_sq[i];
    snap.decomposition.stems.push_back(std::move(sm));
  }
  if (total_stem_sq > 1e-12f) {
    for (std::size_t i = 0; i < stem_list.size(); ++i) {
      snap.decomposition.stems[i].energy_ratio = stem_sq[i] / total_stem_sq;
    }
  }

  float harm_sq_sum = stem_sq[0] + stem_sq[1] + stem_sq[3];
  for (std::size_t i = 4; i < stem_sq.size(); ++i) {
    harm_sq_sum += stem_sq[i];
  }
  const float raw_harm_rms = std::sqrt(harm_sq_sum);
  const float raw_perc_rms = std::sqrt(stem_sq[2]);
  const float flatness = snap.decomposition.spectral_flatness;
  const float noise_weight = std::clamp(flatness * 0.75f, 0.0f, 0.75f);
  snap.decomposition.noise_rms = snap.rms * noise_weight;
  snap.decomposition.harmonic_rms = raw_harm_rms * (1.0f - 0.5f * noise_weight);
  snap.decomposition.percussive_rms =
      raw_perc_rms * (1.0f - 0.5f * noise_weight);

  const float h_sq =
      snap.decomposition.harmonic_rms * snap.decomposition.harmonic_rms;
  const float p_sq =
      snap.decomposition.percussive_rms * snap.decomposition.percussive_rms;
  const float n_sq =
      snap.decomposition.noise_rms * snap.decomposition.noise_rms;
  const float hpn_sum = h_sq + p_sq + n_sq;
  if (hpn_sum > 1e-12f) {
    snap.decomposition.harmonic_ratio = h_sq / hpn_sum;
    snap.decomposition.percussive_ratio = p_sq / hpn_sum;
    snap.decomposition.noise_ratio = n_sq / hpn_sum;
  }

  // Stage 3a: dominant individual frequencies in Hz with cents offset.
  // Compute only the two adjacent STFT frames read by ExtractRefinedPeaks.
  const overtone::core::AudioBuffer& peak_src =
      (!harmonic_mono_.empty() && harmonic_mono_.sample_rate > 0)
          ? harmonic_mono_
          : mix_mono;
  if (!peak_src.empty() && peak_src.sample_rate > 0) {
    constexpr std::size_t kPeakHop = 256;
    const std::size_t peak_len = fft_n + kPeakHop;
    thread_local std::vector<float> peak_samples;
    thread_local overtone::core::Spectrogram peak_spec;
    SliceWindow(peak_src, snap.time_sec, peak_len, peak_samples);
    const int orig_frames =
        (peak_len <= fft_n)
            ? 1
            : static_cast<int>(1 + (peak_len - 1) / kPeakHop);
    const int orig_mid = orig_frames / 2;
    const int first_src = (orig_mid > 0) ? (orig_mid - 1) : 0;
    const int spec_frames = (orig_mid > 0) ? 2 : 1;
    const int num_bins = config_.fft_size / 2 + 1;

    peak_spec.sample_rate = peak_src.sample_rate;
    peak_spec.fft_size = config_.fft_size;
    peak_spec.hop_size = static_cast<int>(kPeakHop);
    peak_spec.num_bins = num_bins;
    peak_spec.num_frames = spec_frames;
    peak_spec.data.resize(static_cast<std::size_t>(spec_frames) *
                          static_cast<std::size_t>(num_bins));

    fft_windowed.resize(fft_n);
    for (int f = 0; f < spec_frames; ++f) {
      const std::size_t start = static_cast<std::size_t>(first_src + f) *
                                kPeakHop;
      const std::size_t copy_n =
          start < peak_len ? std::min(fft_n, peak_len - start) : 0;
      for (std::size_t i = 0; i < copy_n; ++i) {
        fft_windowed[i] = peak_samples[start + i] * window_hann_[i];
      }
      if (copy_n < fft_n) {
        std::fill(fft_windowed.begin() + static_cast<std::ptrdiff_t>(copy_n),
                  fft_windowed.end(), 0.0f);
      }
      const std::size_t row =
          static_cast<std::size_t>(f) * static_cast<std::size_t>(num_bins);
      fft_plan_->ExecuteReal(fft_windowed.data(), peak_spec.data.data() + row);
    }

    const int mid_frame = spec_frames - 1;
    const auto peaks = overtone::spectral::ExtractRefinedPeaks(
        peak_spec, mid_frame, -30.0f,
        static_cast<std::size_t>(std::max(1, config_.max_dominant_freqs)));
    for (const auto& p : peaks) {
      if (p.freq_hz < 35.0 || p.freq_hz > 8000.0) continue;
      DominantFrequency df;
      df.freq_hz = p.freq_hz;
      df.midi = 69.0 + 12.0 * std::log2(p.freq_hz / reference_a4_hz_);
      df.nearest_midi =
          std::clamp(static_cast<int>(std::llround(df.midi)), 0, 127);
      df.note_name = overtone::core::MidiToNoteName(df.nearest_midi);
      df.cents_error =
          overtone::spectral::ComputeCentsError(p.freq_hz, reference_a4_hz_);
      df.magnitude = p.magnitude;
      df.db_fs = LinearToDbFs(
          p.magnitude * (2.0f / static_cast<float>(config_.fft_size)));
      df.bin_index = p.bin_index;
      snap.dominant_freqs.push_back(std::move(df));
    }
  }

  double max_note_dur_sec = 0.0;
  int max_tab_dur_ticks = 0;
  bool tabs_sorted = false;
  const bool has_timing_index = LookupTimingIndex(
      fft_plan_, &max_note_dur_sec, &max_tab_dur_ticks, &tabs_sorted);

  // Stage 3b: binary-search active transcribed MIDI notes overlapping cursor.
  const double active_lo = snap.time_sec - 0.5;
  const double active_hi = snap.time_sec + 2.0;
  const auto note_hi = std::upper_bound(
      target_notes_.begin(), target_notes_.end(), active_hi,
      [](double t, const overtone::core::NoteEvent& n) {
        return t < n.start_sec;
      });
  const auto note_lo =
      has_timing_index
          ? std::lower_bound(
                target_notes_.begin(), note_hi,
                active_lo - max_note_dur_sec,
                [](const overtone::core::NoteEvent& n, double t) {
                  return n.start_sec < t;
                })
          : target_notes_.begin();
  for (auto it = note_lo; it != note_hi; ++it) {
    const auto& n = *it;
    if (n.end_sec < active_lo || n.start_sec > active_hi) continue;
    ActiveNote an;
    an.midi_pitch = n.midi_pitch;
    an.note_name = overtone::core::MidiToNoteName(n.midi_pitch);
    an.freq_hz =
        reference_a4_hz_ *
        std::pow(2.0, (static_cast<double>(n.midi_pitch) - 69.0) / 12.0);
    an.start_sec = n.start_sec;
    an.end_sec = n.end_sec;
    an.velocity = n.velocity;
    an.confidence = n.confidence;
    an.instrument = n.instrument;
    an.is_active_now =
        (snap.time_sec >= n.start_sec && snap.time_sec <= n.end_sec);
    snap.active_notes.push_back(std::move(an));
  }

  // Live chord from sorted, non-overlapping Viterbi chord timeline.
  snap.chord.symbol = "N/C";
  if (!chords_.empty()) {
    const auto ch_it = std::upper_bound(
        chords_.begin(), chords_.end(), snap.time_sec,
        [](double t, const overtone::notation::ChordEvent& c) {
          return t < c.start_sec;
        });
    if (ch_it != chords_.begin()) {
      const auto& ch = *std::prev(ch_it);
      if (snap.time_sec >= ch.start_sec && snap.time_sec <= ch.end_sec) {
        snap.chord = ch;
      }
    }
  }

  // Stage 4: scrolling notation & tablature window.
  const int playhead_tick = SecToTick(snap.time_sec);
  const int win_ticks = std::max(8, config_.tab_window_ticks);
  const int half_ticks = win_ticks / 2;
  int start_tick = std::max(0, playhead_tick - half_ticks);
  if (total_ticks_ > win_ticks) {
    start_tick = std::min(start_tick, total_ticks_ - win_ticks);
  }
  const int end_tick = start_tick + win_ticks;

  snap.notation.divisions = std::max(1, score_.divisions);
  snap.notation.beats_per_measure =
      std::max(1, score_.time_signature.numerator);
  snap.notation.beat_type = std::max(1, score_.time_signature.denominator);
  snap.notation.start_tick = start_tick;
  snap.notation.playhead_tick = playhead_tick;
  snap.notation.window_ticks = win_ticks;
  snap.notation.total_ticks = total_ticks_;
  snap.notation.tuning_name = tuning_.name;
  snap.notation.open_midi = tuning_.open_midi;

  const int measure_ticks =
      ComputeMeasureTicks(score_.divisions, score_.time_signature);
  const std::size_t m_lo =
      static_cast<std::size_t>(std::max(0, start_tick / measure_ticks));
  const std::size_t m_hi = std::min(
      score_.measures.size(),
      static_cast<std::size_t>(std::max(0, end_tick / measure_ticks) + 1));
  for (std::size_t mi = m_lo; mi < m_hi; ++mi) {
    for (const auto& qn : score_.measures[mi].notes) {
      const int note_end = qn.start_tick + qn.duration_ticks;
      if (note_end >= start_tick && qn.start_tick <= end_tick) {
        snap.notation.notes.push_back(qn);
      }
    }
  }

  if (has_timing_index && tabs_sorted) {
    const std::int64_t tab_search_lo =
        static_cast<std::int64_t>(start_tick) -
        static_cast<std::int64_t>(max_tab_dur_ticks);
    const auto tab_hi = std::upper_bound(
        tab_notes_.begin(), tab_notes_.end(), end_tick,
        [](int t, const overtone::core::TabNote& tn) { return t < tn.tick; });
    const auto tab_lo = std::lower_bound(
        tab_notes_.begin(), tab_hi, tab_search_lo,
        [](const overtone::core::TabNote& tn, std::int64_t t) {
          return static_cast<std::int64_t>(tn.tick) < t;
        });
    for (auto it = tab_lo; it != tab_hi; ++it) {
      const auto& tn = *it;
      const std::int64_t note_end =
          static_cast<std::int64_t>(tn.tick) +
          static_cast<std::int64_t>(tn.duration_ticks);
      if (note_end >= static_cast<std::int64_t>(start_tick) &&
          tn.tick <= end_tick) {
        snap.notation.tab_notes.push_back(tn);
      }
    }
  } else {
    for (const auto& tn : tab_notes_) {
      const std::int64_t note_end =
          static_cast<std::int64_t>(tn.tick) +
          static_cast<std::int64_t>(tn.duration_ticks);
      if (note_end >= static_cast<std::int64_t>(start_tick) &&
          tn.tick <= end_tick) {
        snap.notation.tab_notes.push_back(tn);
      }
    }
  }

  if (config_.tab_width_chars > 0) {
    overtone::notation::ScrollingTabOptions tab_opts;
    tab_opts.start_tick = start_tick;
    tab_opts.window_ticks = win_ticks;
    tab_opts.playhead_tick = playhead_tick;
    tab_opts.max_width_chars = config_.tab_width_chars;
    tab_opts.use_ansi = config_.tab_use_ansi;
    tab_opts.show_beat_ruler = true;
    snap.notation.scrolling_ascii_tab =
        overtone::notation::RenderScrollingAsciiTab(
            tab_notes_, tuning_, snap.notation.divisions,
            snap.notation.beats_per_measure, tab_opts);
  }

  return snap;
}

}  // namespace overtone::analysis

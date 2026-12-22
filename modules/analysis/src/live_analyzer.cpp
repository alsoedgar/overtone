#include "overtone/analysis/live_analyzer.h"

#include "overtone/cnn_transcriber/cqt_cnn.h"
#include "overtone/core/dsp.h"
#include "overtone/notation/ascii_tab.h"
#include "overtone/notation/beat_tracker.h"
#include "overtone/notation/key_estimator.h"
#include "overtone/notation/musicxml_writer.h"
#include "overtone/separation/hpss_separator.h"
#include "overtone/spectral/peak_refinement.h"
#include "overtone/transcription/polyphonic_transcriber.h"
#include "overtone/transcription/yin_tracker.h"
#include "overtone/unet_separator/spectral_unet.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <memory>
#include <stdexcept>
#include <utility>

namespace overtone::analysis {
namespace {

constexpr float kDbFloor = -96.0f;
constexpr float kMinStemRmsRatio = 0.05f;
constexpr float kMinFlatnessFloor = 1e-12f;

float LinearToDbFs(float v) {
  if (!std::isfinite(v) || v <= 1e-5f) return kDbFloor;
  return std::max(kDbFloor, 20.0f * std::log10(v));
}

overtone::notation::Tuning ResolveTuning(const std::string& instrument) {
  if (instrument == "guitar") return overtone::notation::GuitarStandardTuning();
  if (instrument == "dropd") return overtone::notation::GuitarDropDTuning();
  if (instrument == "bass") return overtone::notation::BassStandardTuning();
  if (instrument == "ukulele") return overtone::notation::UkuleleStandardTuning();
  throw std::invalid_argument(
      "Unknown instrument: " + instrument +
      " (expected guitar, dropd, bass, or ukulele)");
}

std::unique_ptr<overtone::core::Separator> MakeSeparator(
    const std::string& backend, const std::string& model_path) {
  if (backend == "hpss") {
    return std::make_unique<overtone::separation::HpssSeparator>();
  }
  if (backend == "unet") {
    if (model_path.empty()) {
      throw std::invalid_argument(
          "UNet separator requires a model path (--sep-model)");
    }
    return std::make_unique<overtone::unet_separator::UNetSeparator>(model_path);
  }
  throw std::invalid_argument("Unknown separator backend: " + backend +
                              " (expected hpss or unet)");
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
  throw std::invalid_argument("Unknown transcriber backend: " + backend +
                              " (expected yin, poly, or cnn)");
}

overtone::core::AudioBuffer EnsureMono(const overtone::core::AudioBuffer& buf) {
  if (buf.channels == 1) return buf;
  return buf.ToMono();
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
    const std::size_t lo = static_cast<std::size_t>(
        std::min<double>(samples.size() - 1, std::floor(i * step)));
    const std::size_t hi = std::max(
        lo + 1, static_cast<std::size_t>(
                    std::min<double>(samples.size(), std::ceil((i + 1) * step))));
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
  for (std::size_t i = 1; i < mag.size(); ++i) {
    const double p = static_cast<double>(mag[i]) * static_cast<double>(mag[i]);
    log_sum += std::log(std::max(p, static_cast<double>(kMinFlatnessFloor)));
    arith_sum += p;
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
                         const std::vector<float>& hann, int fft_size,
                         std::vector<float>& out_mag) {
  const std::size_t n = static_cast<std::size_t>(fft_size);
  std::vector<float> windowed(n, 0.0f);
  const std::size_t copy_n = std::min(win_samples.size(), n);
  for (std::size_t i = 0; i < copy_n; ++i) {
    windowed[i] = win_samples[i] * hann[i];
  }

  std::vector<std::complex<float>> bins(n / 2 + 1);
  overtone::core::FftPlan plan(n);
  plan.ExecuteReal(windowed.data(), bins.data());

  const float norm = 2.0f / static_cast<float>(std::max<std::size_t>(1, copy_n));
  out_mag.resize(n / 2 + 1);
  for (std::size_t k = 0; k < out_mag.size(); ++k) {
    out_mag[k] = std::abs(bins[k]) * norm;
  }
}

}  // namespace

LiveAnalyzer::LiveAnalyzer(overtone::core::AudioBuffer mix,
                           LiveAnalyzerConfig config)
    : config_(std::move(config)), tuning_(ResolveTuning(config_.instrument)) {
  if (config_.fft_size <= 0 ||
      !overtone::core::IsPowerOfTwo(static_cast<std::size_t>(config_.fft_size))) {
    config_.fft_size = 2048;
  }
  if (config_.display_bands < 8) config_.display_bands = 8;
  if (config_.stem_bands < 4) config_.stem_bands = 4;
  if (config_.waveform_points < 16) config_.waveform_points = 16;
  if (config_.window_sec <= 0.02) config_.window_sec = 0.25;

  duration_sec_ = mix.duration_sec();
  mix_mono_ = EnsureMono(mix);
  window_hann_ = overtone::core::MakeWindow(
      config_.fft_size, overtone::core::WindowType::kHann, true);

  if (!mix_mono_.empty() && mix_mono_.sample_rate > 0) {
    if (config_.auto_tuning_offset) {
      const auto spec = overtone::core::Stft(
          mix_mono_, std::min(4096, static_cast<int>(overtone::core::NextPowerOfTwo(
                                        std::max<std::size_t>(512, mix_mono_.num_frames())))),
          512, overtone::core::WindowType::kHann);
      if (spec.fft_size >= 512) {
        tuning_cents_offset_ =
            overtone::spectral::EstimateTuningCentsOffset(spec);
        reference_a4_hz_ =
            440.0 * std::pow(2.0, tuning_cents_offset_ / 1200.0);
      }
    }

    auto separator = MakeSeparator(config_.separator_backend,
                                   config_.separator_model_path);
    separator_name_ = separator->Name();
    stems_ = separator->Separate(mix);
    stems_mono_.vocals = EnsureMono(stems_.vocals);
    stems_mono_.bass = EnsureMono(stems_.bass);
    stems_mono_.drums = EnsureMono(stems_.drums);
    stems_mono_.other = EnsureMono(stems_.other);

    beat_grid_ = overtone::notation::TrackBeats(mix_mono_);
    auto transcriber = MakeTranscriber(config_.transcriber_backend,
                                       config_.transcriber_model_path);
    transcriber_name_ = transcriber->Name();

    const float mix_rms = mix_mono_.Rms();
    const bool other_usable =
        stems_mono_.other.Rms() >= kMinStemRmsRatio * mix_rms;

    std::vector<overtone::core::NoteEvent> other_notes;
    if (other_usable) {
      other_notes = transcriber->Transcribe(stems_.other, config_.instrument);
    }
    const auto vocal_notes = transcriber->Transcribe(stems_.vocals, "vocals");
    const auto bass_notes =
        overtone::transcription::YinTranscriber().Transcribe(stems_.bass,
                                                             "bass");

    if (config_.instrument == "bass" && !bass_notes.empty()) {
      target_notes_ = bass_notes;
    } else if (other_usable && !other_notes.empty()) {
      target_notes_ = other_notes;
    } else if (!vocal_notes.empty()) {
      target_notes_ = vocal_notes;
      fallback_note_ = "vocals";
    } else {
      target_notes_ = transcriber->Transcribe(mix, config_.instrument);
      fallback_note_ = "mix";
    }

    key_ = overtone::notation::EstimateKey(target_notes_);
    if (target_notes_.empty()) {
      key_ = overtone::notation::EstimateKeyFromAudio(mix_mono_);
    }

    overtone::notation::ChordEstimatorConfig chord_cfg;
    chord_cfg.reference_a4_hz = reference_a4_hz_;
    if (target_notes_.size() >= 3) {
      chords_ =
          overtone::notation::EstimateChords(target_notes_, beat_grid_, chord_cfg);
    }
    if (chords_.empty()) {
      chords_ = overtone::notation::EstimateChordsFromAudio(
          mix_mono_, beat_grid_, chord_cfg);
    }

    score_ = overtone::notation::QuantizeNotes(target_notes_, beat_grid_, key_);
    tab_notes_ = overtone::notation::SolveTablature(score_, tuning_);

    const int measure_ticks =
        std::max(1, score_.divisions * score_.time_signature.numerator);
    total_ticks_ = static_cast<int>(score_.measures.size()) * measure_ticks;
    for (const auto& tn : tab_notes_) {
      total_ticks_ = std::max(total_ticks_, tn.tick + tn.duration_ticks);
    }

    overtone::notation::MusicXmlOptions xml_opts;
    xml_opts.title = config_.track_title;
    xml_opts.part_name = tuning_.name;
    xml_opts.include_tab = true;
    xml_opts.tuning = tuning_;
    xml_opts.include_chords = !chords_.empty();
    xml_opts.chords = chords_;
    musicxml_ =
        overtone::notation::RenderMusicXml(score_, tab_notes_, xml_opts);
  }
}

int LiveAnalyzer::SecToTick(double time_sec) const {
  if (time_sec <= 0.0) return 0;
  const double bpm =
      (std::isfinite(beat_grid_.bpm) && beat_grid_.bpm > 1e-3) ? beat_grid_.bpm
                                                               : 120.0;
  const double beats = time_sec * (bpm / 60.0);
  const int divisions = std::max(1, score_.divisions);
  return std::max(0, static_cast<int>(std::llround(beats * divisions)));
}

std::vector<float> LiveAnalyzer::ComputeLogBandSpectrumDb(
    const std::vector<float>& linear_mag, int sample_rate, int fft_size,
    float min_hz, float max_hz, int num_bands,
    std::vector<float>* out_centers) const {
  std::vector<float> db(static_cast<std::size_t>(num_bands), kDbFloor);
  if (out_centers) out_centers->assign(static_cast<std::size_t>(num_bands), 0.0f);
  if (linear_mag.size() <= 1 || sample_rate <= 0 || fft_size <= 0) return db;

  const double nyquist = 0.5 * static_cast<double>(sample_rate);
  const double f_lo = std::max(20.0, static_cast<double>(min_hz));
  const double f_hi = std::max(f_lo + 1.0, std::min(nyquist, static_cast<double>(max_hz)));
  const double log_ratio = std::log(f_hi / f_lo);
  const double bin_hz =
      static_cast<double>(sample_rate) / static_cast<double>(fft_size);

  for (int i = 0; i < num_bands; ++i) {
    const double t0 = static_cast<double>(i) / static_cast<double>(num_bands);
    const double t1 = static_cast<double>(i + 1) / static_cast<double>(num_bands);
    const double b_f0 = f_lo * std::exp(t0 * log_ratio);
    const double b_f1 = f_lo * std::exp(t1 * log_ratio);
    if (out_centers) {
      (*out_centers)[static_cast<std::size_t>(i)] =
          static_cast<float>(std::sqrt(b_f0 * b_f1));
    }
    const int k0 = std::clamp(static_cast<int>(std::floor(b_f0 / bin_hz)), 1,
                              static_cast<int>(linear_mag.size()) - 1);
    const int k1 = std::clamp(static_cast<int>(std::ceil(b_f1 / bin_hz)), k0,
                              static_cast<int>(linear_mag.size()) - 1);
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

  const std::size_t fft_n = static_cast<std::size_t>(config_.fft_size);
  std::vector<float> win_mix;
  SliceWindow(mix_mono_, snap.time_sec, fft_n, win_mix);
  ComputeRmsAndPeak(win_mix, &snap.rms, &snap.peak);
  snap.db_fs = LinearToDbFs(snap.rms);
  snap.waveform_peaks = DownsampleWaveform(win_mix, config_.waveform_points);

  std::vector<float> mag_mix;
  ComputeWindowFftMag(win_mix, window_hann_, config_.fft_size, mag_mix);

  snap.spectrum.sample_rate = mix_mono_.sample_rate > 0 ? mix_mono_.sample_rate : 16000;
  snap.spectrum.fft_size = config_.fft_size;
  snap.spectrum.min_hz = 40.0f;
  snap.spectrum.max_hz =
      static_cast<float>(std::min(8000.0, 0.5 * snap.spectrum.sample_rate));
  snap.spectrum.fft_db = ComputeLogBandSpectrumDb(
      mag_mix, snap.spectrum.sample_rate, config_.fft_size,
      snap.spectrum.min_hz, snap.spectrum.max_hz, config_.display_bands,
      &snap.spectrum.freq_hz);

  // Stage 2: live stem energy & spectral decomposition.
  const std::array<std::pair<const char*, const overtone::core::AudioBuffer*>, 4>
      stem_list = {{
          {"vocals", &stems_mono_.vocals},
          {"bass", &stems_mono_.bass},
          {"drums", &stems_mono_.drums},
          {"other", &stems_mono_.other},
      }};
  snap.decomposition.backend = config_.separator_backend;
  snap.decomposition.spectral_flatness = ComputeFlatness(mag_mix);

  std::array<float, 4> stem_sq{};
  float total_stem_sq = 0.0f;
  std::vector<float> win_stem;
  std::vector<float> mag_stem;
  for (std::size_t i = 0; i < stem_list.size(); ++i) {
    StemMetrics sm;
    sm.name = stem_list[i].first;
    SliceWindow(*stem_list[i].second, snap.time_sec, fft_n, win_stem);
    ComputeRmsAndPeak(win_stem, &sm.rms, &sm.peak);
    sm.db_fs = LinearToDbFs(sm.rms);
    ComputeWindowFftMag(win_stem, window_hann_, config_.fft_size, mag_stem);
    sm.spectrum_db = ComputeLogBandSpectrumDb(
        mag_stem, snap.spectrum.sample_rate, config_.fft_size,
        snap.spectrum.min_hz, snap.spectrum.max_hz, config_.stem_bands, nullptr);
    stem_sq[i] = sm.rms * sm.rms;
    total_stem_sq += stem_sq[i];
    snap.decomposition.stems.push_back(std::move(sm));
  }
  if (total_stem_sq > 1e-12f) {
    for (std::size_t i = 0; i < 4; ++i) {
      snap.decomposition.stems[i].energy_ratio = stem_sq[i] / total_stem_sq;
    }
  }

  const float raw_harm_rms =
      std::sqrt(stem_sq[0] + stem_sq[1] + stem_sq[3]);
  const float raw_perc_rms = std::sqrt(stem_sq[2]);
  const float flatness = snap.decomposition.spectral_flatness;
  const float noise_weight = std::clamp(flatness * 0.75f, 0.0f, 0.75f);
  snap.decomposition.noise_rms = snap.rms * noise_weight;
  snap.decomposition.harmonic_rms = raw_harm_rms * (1.0f - 0.5f * noise_weight);
  snap.decomposition.percussive_rms = raw_perc_rms * (1.0f - 0.5f * noise_weight);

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
  if (!mix_mono_.empty() && mix_mono_.sample_rate > 0) {
    overtone::core::AudioBuffer peak_buf;
    peak_buf.sample_rate = mix_mono_.sample_rate;
    peak_buf.channels = 1;
    const std::size_t peak_len = fft_n + 256;
    SliceWindow(mix_mono_, snap.time_sec, peak_len, peak_buf.samples);
    const auto spec = overtone::core::Stft(
        peak_buf, config_.fft_size, 256, overtone::core::WindowType::kHann);
    if (spec.num_frames > 0) {
      const int mid_frame = spec.num_frames / 2;
      const auto peaks = overtone::spectral::ExtractRefinedPeaks(
          spec, mid_frame, -30.0f,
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
  }

  // Stage 3b: active transcribed MIDI notes overlapping cursor.
  for (const auto& n : target_notes_) {
    if (n.end_sec < snap.time_sec - 0.5 || n.start_sec > snap.time_sec + 2.0) {
      continue;
    }
    ActiveNote an;
    an.midi_pitch = n.midi_pitch;
    an.note_name = overtone::core::MidiToNoteName(n.midi_pitch);
    an.freq_hz = reference_a4_hz_ *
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

  // Live chord from Viterbi chord timeline.
  snap.chord.symbol = "N/C";
  for (const auto& ch : chords_) {
    if (snap.time_sec >= ch.start_sec && snap.time_sec <= ch.end_sec) {
      snap.chord = ch;
      break;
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

  for (const auto& m : score_.measures) {
    for (const auto& qn : m.notes) {
      const int note_end = qn.start_tick + qn.duration_ticks;
      if (note_end >= start_tick && qn.start_tick <= end_tick) {
        snap.notation.notes.push_back(qn);
      }
    }
  }
  for (const auto& tn : tab_notes_) {
    const int note_end = tn.tick + tn.duration_ticks;
    if (note_end >= start_tick && tn.tick <= end_tick) {
      snap.notation.tab_notes.push_back(tn);
    }
  }

  overtone::notation::ScrollingTabOptions tab_opts;
  tab_opts.start_tick = start_tick;
  tab_opts.window_ticks = win_ticks;
  tab_opts.playhead_tick = playhead_tick;
  tab_opts.max_width_chars = config_.tab_width_chars;
  tab_opts.use_ansi = config_.tab_use_ansi;
  tab_opts.show_beat_ruler = true;
  snap.notation.scrolling_ascii_tab = overtone::notation::RenderScrollingAsciiTab(
      tab_notes_, tuning_, snap.notation.divisions,
      snap.notation.beats_per_measure, tab_opts);

  return snap;
}

}  // namespace overtone::analysis

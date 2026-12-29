#include "overtone/transcription/yin_tracker.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "overtone/core/dsp.h"

namespace overtone::transcription {
namespace {

constexpr double kRefVelocityRms = 0.35;

// Two-heap running median (O(log L) push, O(1) median, retains capacity).
class RunningMedian {
 public:
  void Clear() {
    low_.clear();
    high_.clear();
  }

  void Push(double value) {
    if (low_.empty() || value <= low_.front()) {
      low_.push_back(value);
      std::push_heap(low_.begin(), low_.end());
    } else {
      high_.push_back(value);
      std::push_heap(high_.begin(), high_.end(), std::greater<double>{});
    }
    if (low_.size() > high_.size() + 1) {
      std::pop_heap(low_.begin(), low_.end());
      const double moved = low_.back();
      low_.pop_back();
      high_.push_back(moved);
      std::push_heap(high_.begin(), high_.end(), std::greater<double>{});
    } else if (high_.size() > low_.size()) {
      std::pop_heap(high_.begin(), high_.end(), std::greater<double>{});
      const double moved = high_.back();
      high_.pop_back();
      low_.push_back(moved);
      std::push_heap(low_.begin(), low_.end());
    }
  }

  double Median() const {
    if (low_.empty()) return 0.0;
    if (low_.size() > high_.size()) return low_.front();
    return 0.5 * (low_.front() + high_.front());
  }

 private:
  std::vector<double> low_;
  std::vector<double> high_;
};

float ComputeRangeRms(const overtone::core::AudioBuffer& mono,
                      double start_sec, double end_sec) {
  if (mono.empty() || end_sec <= start_sec || mono.sample_rate <= 0) {
    return 0.0f;
  }
  const std::size_t total = mono.num_frames();
  const double sr = static_cast<double>(mono.sample_rate);
  const std::size_t f0 = std::min(
      total,
      static_cast<std::size_t>(std::llround(std::max(0.0, start_sec) * sr)));
  const std::size_t f1 = std::min(
      total,
      static_cast<std::size_t>(std::llround(std::max(0.0, end_sec) * sr)));
  if (f1 <= f0) return 0.0f;

  double sum_sq = 0.0;
  for (std::size_t i = f0; i < f1; ++i) {
    const double dv = static_cast<double>(mono.samples[i]);
    sum_sq += dv * dv;
  }
  return static_cast<float>(std::sqrt(sum_sq / static_cast<double>(f1 - f0)));
}

overtone::core::NoteEvent BuildNoteEvent(
    const overtone::core::AudioBuffer& mono, const std::vector<PitchFrame>& seg,
    const std::vector<double>& midis, double median_midi,
    const std::vector<double>& onsets, double hop_sec,
    bool include_pitch_bends, const std::string& instrument) {
  double conf_sum = 0.0;
  for (const auto& f : seg) {
    conf_sum += static_cast<double>(f.confidence);
  }

  const int midi_pitch =
      std::clamp(static_cast<int>(std::llround(median_midi)), 0, 127);

  const double duration = mono.duration_sec();
  double start_sec = std::max(0.0, seg.front().time_sec - 0.5 * hop_sec);
  double end_sec = std::min(duration, seg.back().time_sec + 0.5 * hop_sec);

  // Snap note boundaries to nearby detected onsets when they lie within 40 ms.
  constexpr double kSnapTolSec = 0.04;
  if (!onsets.empty()) {
    const double orig_start = start_sec;
    const double orig_end = end_sec;
    double best_start_dist = kSnapTolSec;
    auto it = std::lower_bound(onsets.begin(), onsets.end(),
                               orig_start - kSnapTolSec);
    for (; it != onsets.end() && *it <= orig_start + kSnapTolSec; ++it) {
      const double ds = std::abs(*it - orig_start);
      if (ds < best_start_dist && *it < orig_end) {
        best_start_dist = ds;
        start_sec = *it;
      }
    }
    double best_end_dist = kSnapTolSec;
    it = std::lower_bound(onsets.begin(), onsets.end(), orig_end - kSnapTolSec);
    for (; it != onsets.end() && *it <= orig_end + kSnapTolSec; ++it) {
      const double de = std::abs(*it - orig_end);
      if (de < best_end_dist && *it > start_sec) {
        best_end_dist = de;
        end_sec = *it;
      }
    }
  }

  const float velocity = std::clamp(
      static_cast<float>(ComputeRangeRms(mono, start_sec, end_sec) /
                         kRefVelocityRms),
      0.1f, 1.0f);
  const float confidence = std::clamp(
      static_cast<float>(conf_sum / static_cast<double>(seg.size())), 0.0f,
      1.0f);

  overtone::core::NoteEvent ev;
  ev.start_sec = start_sec;
  ev.end_sec = end_sec;
  ev.midi_pitch = midi_pitch;
  ev.velocity = velocity;
  ev.confidence = confidence;
  ev.instrument = instrument;

  if (include_pitch_bends) {
    bool has_deviation = false;
    for (double m : midis) {
      if (std::abs((m - static_cast<double>(midi_pitch)) * 100.0) >= 1.0) {
        has_deviation = true;
        break;
      }
    }
    if (has_deviation) {
      ev.pitch_bends.reserve(seg.size());
      for (std::size_t i = 0; i < seg.size(); ++i) {
        const double cents =
            (midis[i] - static_cast<double>(midi_pitch)) * 100.0;
        ev.pitch_bends.push_back(
            overtone::core::PitchBendPoint{seg[i].time_sec, cents});
      }
    }
  }
  return ev;
}

}  // namespace

std::vector<PitchFrame> EstimateYinPitch(
    const overtone::core::AudioBuffer& audio, const YinConfig& config) {
  if (audio.empty() || audio.sample_rate <= 0 || config.frame_size < 8 ||
      config.hop_size <= 0 || config.min_hz <= 0.0f ||
      config.max_hz <= config.min_hz) {
    return {};
  }

  overtone::core::AudioBuffer owned_mono;
  const overtone::core::AudioBuffer* mono_ptr = &audio;
  if (audio.channels != 1) {
    owned_mono = audio.ToMono();
    mono_ptr = &owned_mono;
  }
  const int n_samples = static_cast<int>(mono_ptr->samples.size());
  const int frame_size = config.frame_size;
  if (n_samples < frame_size) return {};

  const int w_int = frame_size / 2;
  const double sr = static_cast<double>(mono_ptr->sample_rate);
  const int tau_min =
      std::max(2, static_cast<int>(std::floor(sr / config.max_hz)));
  const int tau_max =
      std::min(w_int - 1, static_cast<int>(std::ceil(sr / config.min_hz)));
  if (tau_min >= tau_max) return {};

  // Double-precision prefix sums keep d(tau) energy terms free of drift.
  std::vector<double> prefix_sq(static_cast<std::size_t>(n_samples) + 1, 0.0);
  for (int i = 0; i < n_samples; ++i) {
    const double s =
        static_cast<double>(mono_ptr->samples[static_cast<std::size_t>(i)]);
    prefix_sq[static_cast<std::size_t>(i + 1)] =
        prefix_sq[static_cast<std::size_t>(i)] + s * s;
  }

  // Zero-padded linear cross-correlation avoids circular wraparound for all
  // lag values in [0, tau_max]. Use a local FftPlan with real transforms to
  // avoid global mutex contention and halve FFT work.
  const std::size_t fft_n = overtone::core::NextPowerOfTwo(
      static_cast<std::size_t>(w_int + tau_max + 1));
  const std::size_t num_bins = fft_n / 2 + 1;
  const overtone::core::FftPlan fft_plan(fft_n);
  std::vector<float> buf_a(fft_n, 0.0f);
  std::vector<float> buf_b(fft_n, 0.0f);
  std::vector<std::complex<float>> spec_a(num_bins);
  std::vector<std::complex<float>> spec_b(num_bins);
  std::vector<float> corr_buf(fft_n, 0.0f);
  std::vector<double> diff(static_cast<std::size_t>(tau_max + 1), 0.0);
  std::vector<double> cmndf(static_cast<std::size_t>(tau_max + 1), 1.0);
  const int b_len = w_int + tau_max;

  std::vector<PitchFrame> frames;
  const int num_frames = 1 + (n_samples - frame_size) / config.hop_size;
  frames.reserve(static_cast<std::size_t>(num_frames));

  for (int f = 0; f < num_frames; ++f) {
    const int start = f * config.hop_size;
    PitchFrame pf;
    pf.time_sec = (static_cast<double>(start) + 0.5 * frame_size) / sr;

    const double frame_energy =
        prefix_sq[static_cast<std::size_t>(start + frame_size)] -
        prefix_sq[static_cast<std::size_t>(start)];
    const float rms = static_cast<float>(
        std::sqrt(std::max(0.0, frame_energy) / frame_size));
    if (rms < config.min_rms) {
      frames.push_back(pf);
      continue;
    }

    const float* frame_ptr = mono_ptr->samples.data() + start;
    std::copy_n(frame_ptr, w_int, buf_a.data());
    std::copy_n(frame_ptr, b_len, buf_b.data());

    fft_plan.ExecuteReal(buf_a.data(), spec_a.data());
    fft_plan.ExecuteReal(buf_b.data(), spec_b.data());
    for (std::size_t k = 0; k < num_bins; ++k) {
      spec_a[k] = std::conj(spec_a[k]) * spec_b[k];
    }
    fft_plan.ExecuteInverseReal(spec_a.data(), corr_buf.data());

    const double e0 = prefix_sq[static_cast<std::size_t>(start + w_int)] -
                      prefix_sq[static_cast<std::size_t>(start)];
    diff[0] = 0.0;
    cmndf[0] = 1.0;
    double running_sum = 0.0;
    for (int tau = 1; tau <= tau_max; ++tau) {
      const double e_tau =
          prefix_sq[static_cast<std::size_t>(start + w_int + tau)] -
          prefix_sq[static_cast<std::size_t>(start + tau)];
      const double corr =
          static_cast<double>(corr_buf[static_cast<std::size_t>(tau)]);
      const double d = std::max(0.0, e0 + e_tau - 2.0 * corr);
      diff[static_cast<std::size_t>(tau)] = d;
      running_sum += d;
      cmndf[static_cast<std::size_t>(tau)] =
          (running_sum > 1e-12) ? (d * static_cast<double>(tau) / running_sum)
                                : 1.0;
    }

    int tau_best = -1;
    for (int tau = tau_min; tau <= tau_max; ++tau) {
      if (cmndf[static_cast<std::size_t>(tau)] < config.threshold) {
        while (tau + 1 <= tau_max &&
               cmndf[static_cast<std::size_t>(tau + 1)] <
                   cmndf[static_cast<std::size_t>(tau)]) {
          ++tau;
        }
        tau_best = tau;
        break;
      }
    }

    if (tau_best < 0) {
      int global_min_tau = tau_min;
      double global_min_val = cmndf[static_cast<std::size_t>(tau_min)];
      for (int tau = tau_min + 1; tau <= tau_max; ++tau) {
        const double v = cmndf[static_cast<std::size_t>(tau)];
        if (v < global_min_val) {
          global_min_val = v;
          global_min_tau = tau;
        }
      }
      pf.confidence =
          std::clamp(static_cast<float>(1.0 - global_min_val), 0.0f, 1.0f);
      pf.voiced = false;
      (void)global_min_tau;
      frames.push_back(pf);
      continue;
    }

    double better_tau = static_cast<double>(tau_best);
    if (tau_best > 0 && tau_best < tau_max) {
      // CMNDF identifies the valley, but its running normalization skews
      // the interpolated period, especially when the true lag is short.
      const double s0 = diff[static_cast<std::size_t>(tau_best - 1)];
      const double s1 = diff[static_cast<std::size_t>(tau_best)];
      const double s2 = diff[static_cast<std::size_t>(tau_best + 1)];
      const double denom = s0 - 2.0 * s1 + s2;
      if (denom > 1e-12) {
        const double delta = std::clamp(0.5 * (s0 - s2) / denom, -0.5, 0.5);
        better_tau += delta;
      }
    }

    if (better_tau > 0.0) {
      pf.freq_hz = sr / better_tau;
      pf.confidence = std::clamp(
          static_cast<float>(1.0 - cmndf[static_cast<std::size_t>(tau_best)]),
          0.0f, 1.0f);
      pf.voiced = true;
    }
    frames.push_back(pf);
  }
  return frames;
}

YinTranscriber::YinTranscriber() = default;

YinTranscriber::YinTranscriber(Config config) : config_(std::move(config)) {}

std::vector<overtone::core::NoteEvent> YinTranscriber::Transcribe(
    const overtone::core::AudioBuffer& audio,
    const std::string& instrument) const {
  if (audio.empty() || audio.sample_rate <= 0) return {};

  overtone::core::AudioBuffer owned_mono;
  const overtone::core::AudioBuffer* mono_ptr = &audio;
  if (audio.channels != 1) {
    owned_mono = audio.ToMono();
    mono_ptr = &owned_mono;
  }
  std::vector<PitchFrame> frames =
      EstimateYinPitch(*mono_ptr, config_.yin);
  if (frames.empty()) return {};

  // Segmentation belongs at the center of the reference half-window. The
  // other half supplies future samples for the lag search. Using the full
  // buffer center delayed soft attacks and releases by up to 32 ms at 16 kHz.
  const double latency = 0.25 * config_.yin.frame_size / mono_ptr->sample_rate;
  for (auto& frame : frames) frame.time_sec -= latency;

  const std::vector<double> onsets =
      config_.use_onsets ? DetectOnsets(*mono_ptr, config_.onset)
                         : std::vector<double>{};
  const double hop_sec = static_cast<double>(config_.yin.hop_size) /
                         static_cast<double>(mono_ptr->sample_rate);

  std::vector<overtone::core::NoteEvent> notes;
  std::vector<PitchFrame> seg;
  std::vector<double> seg_midis;
  RunningMedian seg_median;
  std::size_t onset_idx = 0;

  auto flush_segment = [&]() {
    if (seg.empty()) return;
    overtone::core::NoteEvent ev =
        BuildNoteEvent(*mono_ptr, seg, seg_midis, seg_median.Median(), onsets,
                       hop_sec, config_.include_pitch_bends, instrument);
    if (ev.duration_sec() >= config_.min_note_duration_sec) {
      notes.push_back(std::move(ev));
    }
    seg.clear();
    seg_midis.clear();
    seg_median.Clear();
  };

  for (std::size_t i = 0; i < frames.size(); ++i) {
    const PitchFrame& cur = frames[i];
    bool onset_crossed = false;
    while (onset_idx < onsets.size() && onsets[onset_idx] <= cur.time_sec) {
      if (i > 0 && onsets[onset_idx] > frames[i - 1].time_sec) {
        onset_crossed = true;
      }
      ++onset_idx;
    }

    if (!cur.voiced || cur.freq_hz <= 0.0) {
      flush_segment();
      continue;
    }

    const double cur_midi = overtone::core::HzToMidi(cur.freq_hz);
    if (!seg.empty()) {
      const double ref_midi = seg_median.Median();
      const bool pitch_changed =
          std::abs(cur_midi - ref_midi) > config_.pitch_change_semitones;
      if (onset_crossed || pitch_changed) {
        flush_segment();
      }
    }

    seg.push_back(cur);
    seg_midis.push_back(cur_midi);
    seg_median.Push(cur_midi);
  }
  flush_segment();

  // Prevent adjacent notes from slightly overlapping after onset snapping.
  for (std::size_t i = 1; i < notes.size(); ++i) {
    if (notes[i - 1].end_sec > notes[i].start_sec) {
      notes[i - 1].end_sec = notes[i].start_sec;
      auto& bends = notes[i - 1].pitch_bends;
      bends.erase(std::remove_if(bends.begin(), bends.end(),
                                 [&](const overtone::core::PitchBendPoint& pb) {
                                   return pb.time_sec > notes[i - 1].end_sec;
                                 }),
                  bends.end());
    }
  }
  notes.erase(std::remove_if(notes.begin(), notes.end(),
                             [&](const overtone::core::NoteEvent& ev) {
                               return ev.duration_sec() <
                                      config_.min_note_duration_sec;
                             }),
              notes.end());
  return notes;
}

YinTranscriber::Config MakeBassYinConfig() {
  YinTranscriber::Config cfg;
  cfg.yin.frame_size = 4096;
  cfg.yin.hop_size = 256;
  cfg.yin.min_hz = 38.0f;
  cfg.yin.max_hz = 400.0f;
  cfg.yin.threshold = 0.15f;
  cfg.yin.min_rms = 0.01f;
  // Match onset detector FFT to low bass periods (E1 = 41.2 Hz -> 24.3 ms) so
  // single cycles do not trigger spurious mid-sustain spectral-flux onsets.
  cfg.onset.fft_size = 4096;
  cfg.onset.hop_size = 512;
  cfg.onset.min_interval_sec = 0.08;
  cfg.min_note_duration_sec = 0.05;
  cfg.pitch_change_semitones = 0.6;
  cfg.use_onsets = true;
  cfg.include_pitch_bends = true;
  return cfg;
}

}  // namespace overtone::transcription

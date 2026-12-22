#include "overtone/transcription/polyphonic_transcriber.h"

#include "overtone/core/dsp.h"
#include "overtone/transcription/onset_detector.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <utility>
#include <vector>

namespace overtone::transcription {
namespace {

constexpr float kMinFramePeak = 1e-3f;
constexpr float kRelativeSilenceGate = 0.08f;
constexpr float kMinFundamentalRatio = 0.15f;
constexpr float kHarmonicCapFactor = 1.2f;

// Normalized main-lobe magnitude response of a periodic Hann window at
// fractional bin offset (zero outside |offset| >= 2).
float HannMainLobe(double bin_offset) {
  const double d = std::abs(bin_offset);
  if (d >= 2.0) return 0.0f;
  if (d < 1e-6) return 1.0f;
  if (std::abs(d - 1.0) < 1e-6) return 0.5f;
  const double pd = std::numbers::pi_v<double> * d;
  return static_cast<float>(std::abs(std::sin(pd) / (pd * (1.0 - d * d))));
}

bool IsLocalPeak(const std::vector<float>& spec, int bin) {
  const int last = static_cast<int>(spec.size()) - 1;
  const float val = spec[static_cast<std::size_t>(bin)];
  const float left =
      (bin > 0) ? spec[static_cast<std::size_t>(bin - 1)] : 0.0f;
  const float right =
      (bin < last) ? spec[static_cast<std::size_t>(bin + 1)] : 0.0f;
  return val >= left && val >= right;
}

}  // namespace

PolyphonicTranscriber::PolyphonicTranscriber() = default;

PolyphonicTranscriber::PolyphonicTranscriber(PolyphonicConfig config)
    : config_(std::move(config)) {}

std::vector<overtone::core::NoteEvent> PolyphonicTranscriber::Transcribe(
    const overtone::core::AudioBuffer& audio, const std::string& instrument) const {
  if (audio.empty() || audio.sample_rate <= 0 ||
      config_.target_sample_rate <= 0 || config_.fft_size <= 0 ||
      config_.hop_size <= 0 || config_.min_midi > config_.max_midi ||
      config_.max_polyphony <= 0 || config_.num_harmonics <= 0) {
    return {};
  }

  const overtone::core::AudioBuffer mono_src =
      audio.channels == 1 ? audio : audio.ToMono();
  const overtone::core::AudioBuffer mono =
      (mono_src.sample_rate == config_.target_sample_rate)
          ? mono_src
          : overtone::core::ResampleAudio(mono_src, config_.target_sample_rate);
  if (mono.empty()) return {};

  const overtone::core::Spectrogram spec =
      overtone::core::Stft(mono, config_.fft_size, config_.hop_size);
  if (spec.num_frames <= 0 || spec.num_bins <= 2) return {};

  const int num_frames = spec.num_frames;
  const int num_bins = spec.num_bins;
  const int num_pitches = config_.max_midi - config_.min_midi + 1;
  const double sr = static_cast<double>(mono.sample_rate);
  const double fft_over_sr = static_cast<double>(config_.fft_size) / sr;
  const double nyquist_bin = 0.48 * static_cast<double>(config_.fft_size);

  std::vector<float> harmonic_weights(
      static_cast<std::size_t>(config_.num_harmonics), 1.0f);
  for (int h = 1; h < config_.num_harmonics; ++h) {
    harmonic_weights[static_cast<std::size_t>(h)] =
        harmonic_weights[static_cast<std::size_t>(h - 1)] *
        config_.harmonic_decay;
  }

  const std::size_t mat_size = static_cast<std::size_t>(num_frames) *
                               static_cast<std::size_t>(num_pitches);
  std::vector<uint8_t> active(mat_size, 0);
  std::vector<float> salience_mat(mat_size, 0.0f);
  std::vector<float> fund_energy_mat(mat_size, 0.0f);

  std::vector<float> orig_mag(static_cast<std::size_t>(num_bins), 0.0f);
  std::vector<float> residual(static_cast<std::size_t>(num_bins), 0.0f);
  std::vector<float> frame_peaks(static_cast<std::size_t>(num_frames), 0.0f);
  float global_max_frame_peak = 0.0f;
  for (int t = 0; t < num_frames; ++t) {
    float peak = 0.0f;
    for (int b = 0; b < num_bins; ++b) {
      peak = std::max(peak, spec.Mag(t, b));
    }
    frame_peaks[static_cast<std::size_t>(t)] = peak;
    if (peak > global_max_frame_peak) global_max_frame_peak = peak;
  }
  const float active_frame_floor =
      std::max(kMinFramePeak, kRelativeSilenceGate * global_max_frame_peak);
  float global_max_fund_mag = 0.0f;

  for (int t = 0; t < num_frames; ++t) {
    const float frame_peak = frame_peaks[static_cast<std::size_t>(t)];
    if (frame_peak <= active_frame_floor) continue;
    for (int b = 0; b < num_bins; ++b) {
      orig_mag[static_cast<std::size_t>(b)] = spec.Mag(t, b);
    }

    const float inv_peak = 1.0f / frame_peak;
    for (int b = 0; b < num_bins; ++b) {
      residual[static_cast<std::size_t>(b)] =
          orig_mag[static_cast<std::size_t>(b)] * inv_peak;
    }

    const std::size_t row =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(num_pitches);

    for (int voice = 0; voice < config_.max_polyphony; ++voice) {
      int best_p = -1;
      float best_sal = 0.0f;
      float best_fund_amp = 0.0f;
      int best_peak_bin = 0;
      double best_k1 = 0.0;

      for (int p = 0; p < num_pitches; ++p) {
        if (active[row + static_cast<std::size_t>(p)] != 0) continue;

        const int midi = config_.min_midi + p;
        const double k1 = overtone::core::MidiToHz(midi) * fft_over_sr;
        if (k1 < 1.0 || k1 >= nyquist_bin) continue;

        const int lo1 = std::max(0, static_cast<int>(std::floor(k1)));
        const int hi1 =
            std::min(num_bins - 1, static_cast<int>(std::ceil(k1)));
        int peak_bin = lo1;
        float fund_amp = residual[static_cast<std::size_t>(lo1)];
        for (int b = lo1 + 1; b <= hi1; ++b) {
          const float v = residual[static_cast<std::size_t>(b)];
          if (v > fund_amp) {
            fund_amp = v;
            peak_bin = b;
          }
        }
        if (fund_amp < kMinFundamentalRatio || !IsLocalPeak(residual, peak_bin)) {
          continue;
        }

        // Capping each overtone contribution by the fundamental suppresses
        // missing-fundamental sub-harmonic ghosts in polyphonic chords.
        float sal_sum = fund_amp;
        float w_sum = harmonic_weights[0];
        for (int h = 2; h <= config_.num_harmonics; ++h) {
          const double kh = static_cast<double>(h) * k1;
          if (kh >= nyquist_bin) break;
          const int lo = std::max(0, static_cast<int>(std::floor(kh)) - 1);
          const int hi =
              std::min(num_bins - 1, static_cast<int>(std::ceil(kh)) + 1);
          float amp_h = 0.0f;
          for (int b = lo; b <= hi; ++b) {
            amp_h = std::max(amp_h, residual[static_cast<std::size_t>(b)]);
          }
          const float w_h = harmonic_weights[static_cast<std::size_t>(h - 1)];
          sal_sum += w_h * std::min(amp_h, kHarmonicCapFactor * fund_amp);
          w_sum += w_h;
        }

        const float norm_sal = (w_sum > 0.0f) ? (sal_sum / w_sum) : 0.0f;
        if (norm_sal > best_sal) {
          best_sal = norm_sal;
          best_p = p;
          best_fund_amp = fund_amp;
          best_peak_bin = peak_bin;
          best_k1 = k1;
        }
      }

      if (best_p < 0 || best_sal < config_.salience_threshold) break;

      active[row + static_cast<std::size_t>(best_p)] = 1;
      salience_mat[row + static_cast<std::size_t>(best_p)] = best_sal;
      const float orig_fund = orig_mag[static_cast<std::size_t>(best_peak_bin)];
      fund_energy_mat[row + static_cast<std::size_t>(best_p)] = orig_fund;
      if (orig_fund > global_max_fund_mag) global_max_fund_mag = orig_fund;

      // Peel the detected note's Hann main-lobe harmonic template from the
      // residual while leaving excess energy from colliding chord tones intact.
      const float lobe_at_peak =
          std::max(0.5f, HannMainLobe(best_peak_bin - best_k1));
      const float est_fund_peak = best_fund_amp / lobe_at_peak;
      for (int h = 1; h <= config_.num_harmonics; ++h) {
        const double kh = static_cast<double>(h) * best_k1;
        if (kh >= static_cast<double>(num_bins - 1)) break;
        const float w_h = harmonic_weights[static_cast<std::size_t>(h - 1)];
        const float peel_peak =
            (h == 1) ? (est_fund_peak * 1.15f) : (est_fund_peak * w_h * 1.05f);
        const int lo = std::max(0, static_cast<int>(std::floor(kh)) - 2);
        const int hi =
            std::min(num_bins - 1, static_cast<int>(std::ceil(kh)) + 2);
        for (int b = lo; b <= hi; ++b) {
          const float sub = peel_peak * HannMainLobe(b - kh);
          residual[static_cast<std::size_t>(b)] =
              std::max(0.0f, residual[static_cast<std::size_t>(b)] - sub);
        }
      }
    }
  }

  // 3-frame majority vote suppresses single-frame glitches and bridges
  // single-frame dropouts inside sustained chords.
  std::vector<uint8_t> smoothed = active;
  if (num_frames >= 3) {
    for (int p = 0; p < num_pitches; ++p) {
      for (int t = 1; t < num_frames - 1; ++t) {
        const int sum =
            active[static_cast<std::size_t>(t - 1) *
                       static_cast<std::size_t>(num_pitches) +
                   static_cast<std::size_t>(p)] +
            active[static_cast<std::size_t>(t) *
                       static_cast<std::size_t>(num_pitches) +
                   static_cast<std::size_t>(p)] +
            active[static_cast<std::size_t>(t + 1) *
                       static_cast<std::size_t>(num_pitches) +
                   static_cast<std::size_t>(p)];
        smoothed[static_cast<std::size_t>(t) *
                     static_cast<std::size_t>(num_pitches) +
                 static_cast<std::size_t>(p)] = (sum >= 2) ? 1 : 0;
      }
      smoothed[static_cast<std::size_t>(p)] =
          (active[static_cast<std::size_t>(p)] &&
           active[static_cast<std::size_t>(num_pitches) +
                  static_cast<std::size_t>(p)])
              ? 1
              : 0;
      const std::size_t last_row =
          static_cast<std::size_t>(num_frames - 1) *
          static_cast<std::size_t>(num_pitches);
      const std::size_t prev_row =
          static_cast<std::size_t>(num_frames - 2) *
          static_cast<std::size_t>(num_pitches);
      smoothed[last_row + static_cast<std::size_t>(p)] =
          (active[last_row + static_cast<std::size_t>(p)] &&
           active[prev_row + static_cast<std::size_t>(p)])
              ? 1
              : 0;
    }
  }

  const double duration_sec = mono.duration_sec();
  const double half_fft_sec = 0.5 * static_cast<double>(config_.fft_size) / sr;
  const double hop_sec = static_cast<double>(config_.hop_size) / sr;
  std::vector<double> frame_times(static_cast<std::size_t>(num_frames), 0.0);
  for (int t = 0; t < num_frames; ++t) {
    frame_times[static_cast<std::size_t>(t)] =
        std::clamp(spec.FrameToSec(t) + half_fft_sec, 0.0, duration_sec);
  }

  std::vector<uint8_t> onset_before_frame(static_cast<std::size_t>(num_frames),
                                          0);
  if (config_.use_onset_retrigger) {
    const std::vector<double> onsets = DetectOnsets(mono);
    std::size_t oi = 0;
    for (int t = 1; t < num_frames; ++t) {
      while (oi < onsets.size() &&
             onsets[oi] <= frame_times[static_cast<std::size_t>(t)]) {
        if (onsets[oi] > frame_times[static_cast<std::size_t>(t - 1)]) {
          onset_before_frame[static_cast<std::size_t>(t)] = 1;
        }
        ++oi;
      }
    }
  }

  std::vector<overtone::core::NoteEvent> notes;
  for (int p = 0; p < num_pitches; ++p) {
    const int midi = config_.min_midi + p;
    int seg_start = -1;

    auto emit_note = [&](int t0, int t1_inclusive) {
      const double start_sec = std::max(
          0.0, frame_times[static_cast<std::size_t>(t0)] - 0.5 * hop_sec);
      const double end_sec =
          std::min(duration_sec,
                   frame_times[static_cast<std::size_t>(t1_inclusive)] +
                       0.5 * hop_sec);
      if (end_sec - start_sec < config_.min_note_sec) return;

      double sal_sum = 0.0;
      double energy_sum = 0.0;
      int count = 0;
      for (int t = t0; t <= t1_inclusive; ++t) {
        const std::size_t idx =
            static_cast<std::size_t>(t) *
                static_cast<std::size_t>(num_pitches) +
            static_cast<std::size_t>(p);
        sal_sum += static_cast<double>(salience_mat[idx]);
        energy_sum += static_cast<double>(fund_energy_mat[idx]);
        ++count;
      }
      const float mean_sal =
          (count > 0) ? static_cast<float>(sal_sum / count) : 0.0f;
      const float mean_energy =
          (count > 0) ? static_cast<float>(energy_sum / count) : 0.0f;
      const float velocity =
          (global_max_fund_mag > 1e-6f)
              ? std::clamp(0.9f * (mean_energy / global_max_fund_mag), 0.15f,
                           1.0f)
              : 0.5f;

      overtone::core::NoteEvent ev;
      ev.start_sec = start_sec;
      ev.end_sec = end_sec;
      ev.midi_pitch = midi;
      ev.velocity = velocity;
      ev.confidence = std::clamp(mean_sal, 0.0f, 1.0f);
      ev.instrument = instrument;
      notes.push_back(std::move(ev));
    };

    for (int t = 0; t < num_frames; ++t) {
      const bool on = smoothed[static_cast<std::size_t>(t) *
                                   static_cast<std::size_t>(num_pitches) +
                               static_cast<std::size_t>(p)] != 0;
      if (on) {
        if (seg_start < 0) {
          seg_start = t;
        } else if (onset_before_frame[static_cast<std::size_t>(t)] != 0 &&
                   frame_times[static_cast<std::size_t>(t)] -
                           frame_times[static_cast<std::size_t>(seg_start)] >=
                       config_.min_note_sec) {
          emit_note(seg_start, t - 1);
          seg_start = t;
        }
      } else if (seg_start >= 0) {
        emit_note(seg_start, t - 1);
        seg_start = -1;
      }
    }
    if (seg_start >= 0) {
      emit_note(seg_start, num_frames - 1);
    }
  }

  std::sort(notes.begin(), notes.end(),
            [](const overtone::core::NoteEvent& a, const overtone::core::NoteEvent& b) {
              if (a.start_sec != b.start_sec) return a.start_sec < b.start_sec;
              return a.midi_pitch < b.midi_pitch;
            });
  return notes;
}

}  // namespace overtone::transcription

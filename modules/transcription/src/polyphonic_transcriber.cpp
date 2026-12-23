#include "overtone/transcription/polyphonic_transcriber.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "overtone/core/dsp.h"
#include "overtone/transcription/onset_detector.h"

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

struct HarmonicTemplate {
  int sal_lo = 0;
  int sal_hi = 0;
  float weight = 0.0f;
  bool in_salience = false;

  int peel_lo = 0;
  int peel_hi = 0;
  float peel_scale = 0.0f;
  // [floor(kh) - 2, ceil(kh) + 2] spans at most 6 bins.
  static constexpr int kMaxPeelBins = 6;
  std::array<float, kMaxPeelBins> peel_lobes{};
};

struct PitchTemplate {
  bool valid = false;
  int lo1 = 0;
  int hi1 = 0;
  std::array<float, 2> peak_lobes{1.0f, 1.0f};
  std::vector<HarmonicTemplate> harmonics;
};

}  // namespace

PolyphonicTranscriber::PolyphonicTranscriber() = default;

PolyphonicTranscriber::PolyphonicTranscriber(PolyphonicConfig config)
    : config_(std::move(config)) {}

std::vector<overtone::core::NoteEvent> PolyphonicTranscriber::Transcribe(
    const overtone::core::AudioBuffer& audio,
    const std::string& instrument) const {
  if (audio.empty() || audio.sample_rate <= 0 ||
      config_.target_sample_rate <= 0 || config_.fft_size <= 0 ||
      config_.hop_size <= 0 || config_.min_midi > config_.max_midi ||
      config_.max_polyphony <= 0 || config_.num_harmonics <= 0) {
    return {};
  }

  overtone::core::AudioBuffer owned_mono;
  const overtone::core::AudioBuffer* mono_ptr = &audio;
  if (audio.channels != 1) {
    owned_mono = audio.ToMono();
    mono_ptr = &owned_mono;
  }
  if (mono_ptr->sample_rate != config_.target_sample_rate) {
    owned_mono =
        overtone::core::ResampleAudio(*mono_ptr, config_.target_sample_rate);
    mono_ptr = &owned_mono;
  }
  if (mono_ptr->empty()) return {};

  const overtone::core::Spectrogram spec =
      overtone::core::Stft(*mono_ptr, config_.fft_size, config_.hop_size);
  if (spec.num_frames <= 0 || spec.num_bins <= 2) return {};

  const int num_frames = spec.num_frames;
  const int num_bins = spec.num_bins;
  const int num_pitches = config_.max_midi - config_.min_midi + 1;
  const double sr = static_cast<double>(mono_ptr->sample_rate);
  const double fft_over_sr = static_cast<double>(config_.fft_size) / sr;
  const double nyquist_bin = 0.48 * static_cast<double>(config_.fft_size);

  std::vector<float> harmonic_weights(
      static_cast<std::size_t>(config_.num_harmonics), 1.0f);
  for (int h = 1; h < config_.num_harmonics; ++h) {
    harmonic_weights[static_cast<std::size_t>(h)] =
        harmonic_weights[static_cast<std::size_t>(h - 1)] *
        config_.harmonic_decay;
  }

  std::vector<PitchTemplate> templates(static_cast<std::size_t>(num_pitches));
  for (int p = 0; p < num_pitches; ++p) {
    const int midi = config_.min_midi + p;
    const double k1 = overtone::core::MidiToHz(midi) * fft_over_sr;
    if (k1 < 1.0 || k1 >= nyquist_bin) continue;

    PitchTemplate& tpl = templates[static_cast<std::size_t>(p)];
    tpl.valid = true;
    tpl.lo1 = std::max(0, static_cast<int>(std::floor(k1)));
    tpl.hi1 = std::min(num_bins - 1, static_cast<int>(std::ceil(k1)));
    for (int b = tpl.lo1; b <= tpl.hi1; ++b) {
      tpl.peak_lobes[static_cast<std::size_t>(b - tpl.lo1)] =
          std::max(0.5f, HannMainLobe(b - k1));
    }

    tpl.harmonics.reserve(static_cast<std::size_t>(config_.num_harmonics));
    for (int h = 1; h <= config_.num_harmonics; ++h) {
      const double kh = static_cast<double>(h) * k1;
      if (kh >= static_cast<double>(num_bins - 1)) break;

      HarmonicTemplate ht;
      ht.weight = harmonic_weights[static_cast<std::size_t>(h - 1)];
      ht.in_salience = (kh < nyquist_bin);
      if (h >= 2 && ht.in_salience) {
        ht.sal_lo = std::max(0, static_cast<int>(std::floor(kh)) - 1);
        ht.sal_hi =
            std::min(num_bins - 1, static_cast<int>(std::ceil(kh)) + 1);
      }
      ht.peel_scale = (h == 1) ? 1.15f : (ht.weight * 1.05f);
      ht.peel_lo = std::max(0, static_cast<int>(std::floor(kh)) - 2);
      ht.peel_hi =
          std::min(num_bins - 1, static_cast<int>(std::ceil(kh)) + 2);
      for (int b = ht.peel_lo; b <= ht.peel_hi; ++b) {
        ht.peel_lobes[static_cast<std::size_t>(b - ht.peel_lo)] =
            HannMainLobe(b - kh);
      }
      tpl.harmonics.push_back(ht);
    }
  }

  const std::size_t mat_size = static_cast<std::size_t>(num_frames) *
                               static_cast<std::size_t>(num_pitches);
  std::vector<uint8_t> active(mat_size, 0);
  std::vector<float> salience_mat(mat_size, 0.0f);
  std::vector<float> fund_energy_mat(mat_size, 0.0f);

  std::vector<float> orig_mag(static_cast<std::size_t>(num_bins), 0.0f);
  std::vector<float> residual(static_cast<std::size_t>(num_bins), 0.0f);
  std::vector<int> frame_candidates;
  frame_candidates.reserve(static_cast<std::size_t>(num_pitches));
  std::vector<float> frame_peaks(static_cast<std::size_t>(num_frames), 0.0f);
  float global_max_frame_peak = 0.0f;
  for (int t = 0; t < num_frames; ++t) {
    float max_pow = 0.0f;
    for (int b = 0; b < num_bins; ++b) {
      max_pow = std::max(max_pow, spec.Power(t, b));
    }
    const float peak = std::sqrt(max_pow);
    frame_peaks[static_cast<std::size_t>(t)] = peak;
    if (peak > global_max_frame_peak) global_max_frame_peak = peak;
  }
  const float active_frame_floor =
      std::max(kMinFramePeak, kRelativeSilenceGate * global_max_frame_peak);
  float global_max_fund_mag = 0.0f;

  for (int t = 0; t < num_frames; ++t) {
    const float frame_peak = frame_peaks[static_cast<std::size_t>(t)];
    if (frame_peak <= active_frame_floor) continue;

    const float inv_peak = 1.0f / frame_peak;
    for (int b = 0; b < num_bins; ++b) {
      const float m = spec.Mag(t, b);
      orig_mag[static_cast<std::size_t>(b)] = m;
      residual[static_cast<std::size_t>(b)] = m * inv_peak;
    }

    // Residual only decreases during peeling, so pitches below the fundamental
    // ratio in the unpeeled frame can be skipped across all voice iterations.
    frame_candidates.clear();
    for (int p = 0; p < num_pitches; ++p) {
      const PitchTemplate& tpl = templates[static_cast<std::size_t>(p)];
      if (!tpl.valid) continue;
      float band_peak = residual[static_cast<std::size_t>(tpl.lo1)];
      for (int b = tpl.lo1 + 1; b <= tpl.hi1; ++b) {
        band_peak = std::max(band_peak, residual[static_cast<std::size_t>(b)]);
      }
      if (band_peak >= kMinFundamentalRatio) {
        frame_candidates.push_back(p);
      }
    }

    const std::size_t row =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(num_pitches);

    for (int voice = 0; voice < config_.max_polyphony; ++voice) {
      int best_p = -1;
      float best_sal = 0.0f;
      float best_fund_amp = 0.0f;
      int best_peak_bin = 0;

      for (int p : frame_candidates) {
        if (active[row + static_cast<std::size_t>(p)] != 0) continue;

        const PitchTemplate& tpl = templates[static_cast<std::size_t>(p)];
        int peak_bin = tpl.lo1;
        float fund_amp = residual[static_cast<std::size_t>(tpl.lo1)];
        for (int b = tpl.lo1 + 1; b <= tpl.hi1; ++b) {
          const float v = residual[static_cast<std::size_t>(b)];
          if (v > fund_amp) {
            fund_amp = v;
            peak_bin = b;
          }
        }
        if (fund_amp < kMinFundamentalRatio ||
            !IsLocalPeak(residual, peak_bin)) {
          continue;
        }

        // Capping each overtone contribution by the fundamental suppresses
        // missing-fundamental sub-harmonic ghosts in polyphonic chords.
        float sal_sum = fund_amp;
        float w_sum = harmonic_weights[0];
        for (std::size_t hi = 1; hi < tpl.harmonics.size(); ++hi) {
          const HarmonicTemplate& ht = tpl.harmonics[hi];
          if (!ht.in_salience) break;
          float amp_h = 0.0f;
          for (int b = ht.sal_lo; b <= ht.sal_hi; ++b) {
            amp_h = std::max(amp_h, residual[static_cast<std::size_t>(b)]);
          }
          sal_sum += ht.weight * std::min(amp_h, kHarmonicCapFactor * fund_amp);
          w_sum += ht.weight;
        }

        const float norm_sal = (w_sum > 0.0f) ? (sal_sum / w_sum) : 0.0f;
        if (norm_sal > best_sal) {
          best_sal = norm_sal;
          best_p = p;
          best_fund_amp = fund_amp;
          best_peak_bin = peak_bin;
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
      const PitchTemplate& best_tpl =
          templates[static_cast<std::size_t>(best_p)];
      const float lobe_at_peak =
          best_tpl.peak_lobes[static_cast<std::size_t>(best_peak_bin -
                                                       best_tpl.lo1)];
      const float est_fund_peak = best_fund_amp / lobe_at_peak;
      for (const HarmonicTemplate& ht : best_tpl.harmonics) {
        const float peel_peak = est_fund_peak * ht.peel_scale;
        for (int b = ht.peel_lo; b <= ht.peel_hi; ++b) {
          const float sub =
              peel_peak *
              ht.peel_lobes[static_cast<std::size_t>(b - ht.peel_lo)];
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

  const double duration_sec = mono_ptr->duration_sec();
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
    const std::vector<double> onsets = DetectOnsets(*mono_ptr);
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
            [](const overtone::core::NoteEvent& a,
               const overtone::core::NoteEvent& b) {
              if (a.start_sec != b.start_sec) return a.start_sec < b.start_sec;
              return a.midi_pitch < b.midi_pitch;
            });

  // Suppress weak harmonic ghost overtones (+12/+19/+24/+28/+31 semitones)
  // triggered concurrently by distorted guitar or saturated timbres.
  std::vector<uint8_t> keep(notes.size(), 1);
  for (std::size_t i = 0; i < notes.size(); ++i) {
    if (!keep[i]) continue;
    for (std::size_t j = 0; j < notes.size(); ++j) {
      if (i == j || !keep[j]) continue;
      if (std::abs(notes[i].start_sec - notes[j].start_sec) > 0.06) continue;
      const int diff = notes[i].midi_pitch - notes[j].midi_pitch;
      const bool is_harmonic =
          (diff == 12 || diff == 19 || diff == 24 || diff == 28 || diff == 31);
      if (is_harmonic && notes[i].velocity < 0.55f * notes[j].velocity) {
        keep[i] = 0;
        break;
      }
    }
  }
  std::vector<overtone::core::NoteEvent> filtered;
  filtered.reserve(notes.size());
  for (std::size_t i = 0; i < notes.size(); ++i) {
    if (keep[i]) filtered.push_back(std::move(notes[i]));
  }
  return filtered;
}

}  // namespace overtone::transcription

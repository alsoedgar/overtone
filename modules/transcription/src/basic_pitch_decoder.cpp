#include "overtone/transcription/basic_pitch_decoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "overtone/core/dsp.h"
#include "overtone/core/onnx_ep.h"
#include "overtone/core/onnx_session.h"

#ifdef OVT_USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace overtone::transcription {
namespace {

bool ParseJsonNumberField(const std::string& json, const char* key,
                          float* out_value) {
  const std::string token = std::string("\"") + key + "\"";
  const std::size_t kpos = json.find(token);
  if (kpos == std::string::npos) return false;
  std::size_t pos = json.find(':', kpos + token.size());
  if (pos == std::string::npos) return false;
  ++pos;
  while (pos < json.size() &&
         (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\r' ||
          json[pos] == '\n')) {
    ++pos;
  }
  const char* begin = json.c_str() + pos;
  char* end = nullptr;
  const float val = std::strtof(begin, &end);
  if (end == begin || !std::isfinite(val) || val <= 0.0f || val >= 1.0f) {
    return false;
  }
  *out_value = val;
  return true;
}

BasicPitchConfig ApplyCalibrationSidecar(const std::string& model_path,
                                         BasicPitchConfig config) {
  const std::filesystem::path sidecar(model_path + ".calibration.json");
  std::error_code ec;
  if (!std::filesystem::is_regular_file(sidecar, ec) || ec) return config;
  std::ifstream in(sidecar);
  if (!in) return config;
  std::ostringstream buf;
  buf << in.rdbuf();
  const std::string json = buf.str();
  float note_thresh = 0.0f;
  float onset_thresh = 0.0f;
  if (ParseJsonNumberField(json, "note_thresh", &note_thresh)) {
    config.frame_threshold = note_thresh;
  }
  if (ParseJsonNumberField(json, "onset_thresh", &onset_thresh)) {
    config.onset_threshold = onset_thresh;
  }
  return config;
}

}  // namespace

std::vector<overtone::core::NoteEvent> DecodeBasicPitchOutputs(
    const BasicPitchOutputs& out, const BasicPitchConfig& config,
    const std::string& instrument) {
  if (out.num_frames <= 0 || config.num_pitches <= 0 ||
      config.frame_rate_hz <= 0.0) {
    return {};
  }

  const std::size_t num_frames = static_cast<std::size_t>(out.num_frames);
  const std::size_t num_pitches = static_cast<std::size_t>(config.num_pitches);
  const std::size_t expected_note_size = num_frames * num_pitches;
  if (out.note.size() < expected_note_size ||
      out.onset.size() < expected_note_size) {
    throw std::invalid_argument(
        "DecodeBasicPitchOutputs: note/onset tensor smaller than [T, P]");
  }

  const int bins_per_semi = config.contour_bins_per_semitone;
  const bool has_contour =
      config.include_pitch_bends && bins_per_semi > 0 && !out.contour.empty();
  const std::size_t total_contour_bins =
      has_contour ? num_pitches * static_cast<std::size_t>(bins_per_semi) : 0;
  if (has_contour && out.contour.size() < num_frames * total_contour_bins) {
    throw std::invalid_argument(
        "DecodeBasicPitchOutputs: contour tensor smaller than [T, P * B]");
  }

  const double frame_dur_sec = 1.0 / config.frame_rate_hz;
  const int t_count = out.num_frames;
  const int p_count = config.num_pitches;
  const int half_contour_win = std::max(0, bins_per_semi / 2);

  std::vector<overtone::core::NoteEvent> notes;

  for (int p = 0; p < p_count; ++p) {
    std::vector<int> onset_frames;
    for (int t = 0; t < t_count; ++t) {
      const float val = out.onset[static_cast<std::size_t>(t) * num_pitches +
                                  static_cast<std::size_t>(p)];
      if (val < config.onset_threshold) continue;
      const float prev =
          (t > 0) ? out.onset[static_cast<std::size_t>(t - 1) * num_pitches +
                              static_cast<std::size_t>(p)]
                  : -1.0f;
      const float next =
          (t + 1 < t_count)
              ? out.onset[static_cast<std::size_t>(t + 1) * num_pitches +
                          static_cast<std::size_t>(p)]
              : -1.0f;
      if (val > prev && val >= next) {
        // An unsupported peak cannot start a note and should never suppress
        // a nearby attack that the frame head does support.
        const auto index = static_cast<std::size_t>(t) * num_pitches +
                           static_cast<std::size_t>(p);
        if (out.note[index] < config.frame_threshold &&
            (t + 1 == t_count ||
             out.note[index + num_pitches] < config.frame_threshold)) {
          continue;
        }
        // A weaker shoulder must not truncate a stronger onset before the
        // minimum note duration. Keep only the best-supported local peak.
        if (!onset_frames.empty() &&
            (t - onset_frames.back()) * frame_dur_sec < config.min_note_sec) {
          const auto prior = static_cast<std::size_t>(onset_frames.back()) *
                                 num_pitches +
                             static_cast<std::size_t>(p);
          if (val > out.onset[prior]) onset_frames.back() = t;
        } else {
          onset_frames.push_back(t);
        }
      }
    }

    for (std::size_t oi = 0; oi < onset_frames.size(); ++oi) {
      const int t_start = onset_frames[oi];
      const int limit =
          (oi + 1 < onset_frames.size()) ? onset_frames[oi + 1] : t_count;

      float note_at_start =
          out.note[static_cast<std::size_t>(t_start) * num_pitches +
                   static_cast<std::size_t>(p)];
      int t_end = t_start;
      if (note_at_start >= config.frame_threshold) {
        t_end = t_start + 1;
      } else if (t_start + 1 < limit &&
                 out.note[static_cast<std::size_t>(t_start + 1) * num_pitches +
                          static_cast<std::size_t>(p)] >=
                     config.frame_threshold) {
        t_end = t_start + 2;
      } else {
        continue;
      }

      while (t_end < limit) {
        const float cur =
            out.note[static_cast<std::size_t>(t_end) * num_pitches +
                     static_cast<std::size_t>(p)];
        if (cur >= config.frame_threshold) {
          ++t_end;
          continue;
        }
        // Bridge isolated 1-frame dropouts inside a sustained note.
        if (t_end + 1 < limit &&
            out.note[static_cast<std::size_t>(t_end + 1) * num_pitches +
                     static_cast<std::size_t>(p)] >= config.frame_threshold) {
          t_end += 2;
          continue;
        }
        break;
      }

      const double start_sec = static_cast<double>(t_start) * frame_dur_sec;
      const double end_sec = static_cast<double>(t_end) * frame_dur_sec;
      if (end_sec - start_sec < config.min_note_sec) continue;

      double note_sum = 0.0;
      for (int t = t_start; t < t_end; ++t) {
        note_sum += static_cast<double>(
            out.note[static_cast<std::size_t>(t) * num_pitches +
                     static_cast<std::size_t>(p)]);
      }
      const float mean_note =
          static_cast<float>(note_sum / static_cast<double>(t_end - t_start));
      const float onset_val =
          out.onset[static_cast<std::size_t>(t_start) * num_pitches +
                    static_cast<std::size_t>(p)];

      overtone::core::NoteEvent ev;
      ev.start_sec = start_sec;
      ev.end_sec = end_sec;
      ev.midi_pitch = config.midi_offset + p;
      ev.velocity = std::clamp(0.5f * onset_val + 0.5f * mean_note, 0.0f, 1.0f);
      ev.confidence = std::clamp(mean_note, 0.0f, 1.0f);
      ev.instrument = instrument;

      if (has_contour) {
        // Basic Pitch centers each semitone at bin p * B + B / 2 (e.g., 3p + 1
        // for B = 3), giving -33.3, 0, and +33.3 cents across adjacent bins.
        const int pitch_bin_lo = p * bins_per_semi;
        const int pitch_bin_hi = pitch_bin_lo + bins_per_semi - 1;
        const int center_bin = pitch_bin_lo + bins_per_semi / 2;
        const int bin_lo =
            std::max({0, pitch_bin_lo, center_bin - half_contour_win});
        const int bin_hi =
            std::min({static_cast<int>(total_contour_bins) - 1, pitch_bin_hi,
                      center_bin + half_contour_win});
        const double cents_per_bin = 100.0 / static_cast<double>(bins_per_semi);

        std::vector<overtone::core::PitchBendPoint> bends;
        bends.reserve(static_cast<std::size_t>(t_end - t_start));
        bool any_nonzero = false;

        for (int t = t_start; t < t_end; ++t) {
          const std::size_t row =
              static_cast<std::size_t>(t) * total_contour_bins;
          int best_bin = center_bin;
          float best_val = 0.0f;
          for (int b = bin_lo; b <= bin_hi; ++b) {
            const float v = out.contour[row + static_cast<std::size_t>(b)];
            if (v > best_val) {
              best_val = v;
              best_bin = b;
            }
          }
          if (best_val > 0.0f && best_val >= config.min_contour_prob) {
            // Probability-weighted centroid over [best_bin - 1, best_bin + 1]
            // clamped to this semitone's contour bins gives smooth sub-bin
            // bends without bleeding into neighboring semitones.
            const int interp_lo = std::max(bin_lo, best_bin - 1);
            const int interp_hi = std::min(bin_hi, best_bin + 1);
            double w_sum = 0.0;
            double offset_sum = 0.0;
            for (int b = interp_lo; b <= interp_hi; ++b) {
              const float v = out.contour[row + static_cast<std::size_t>(b)];
              if (v > 0.0f) {
                const double w = static_cast<double>(v);
                w_sum += w;
                offset_sum += w * static_cast<double>(b - center_bin);
              }
            }
            const double bin_offset =
                (w_sum > 0.0) ? (offset_sum / w_sum)
                              : static_cast<double>(best_bin - center_bin);
            const double cents = bin_offset * cents_per_bin;
            if (std::abs(cents) > 1e-6) any_nonzero = true;
            bends.push_back(overtone::core::PitchBendPoint{
                static_cast<double>(t) * frame_dur_sec, cents});
          }
        }
        if (any_nonzero) {
          // 3-point median smooth removes single-frame contour jitter while
          // preserving sustained guitar bends and vibrato.
          if (bends.size() >= 3) {
            std::vector<double> smoothed(bends.size());
            smoothed.front() = bends.front().cents;
            smoothed.back() = bends.back().cents;
            for (std::size_t k = 1; k + 1 < bends.size(); ++k) {
              double a = bends[k - 1].cents;
              double b = bends[k].cents;
              double c = bends[k + 1].cents;
              if (a > b) std::swap(a, b);
              if (b > c) std::swap(b, c);
              if (a > b) std::swap(a, b);
              smoothed[k] = b;
            }
            for (std::size_t k = 0; k < bends.size(); ++k) {
              bends[k].cents = smoothed[k];
            }
          }
          ev.pitch_bends = std::move(bends);
        }
      }

      notes.push_back(std::move(ev));
    }
  }

  std::sort(notes.begin(), notes.end(),
            [](const overtone::core::NoteEvent& a,
               const overtone::core::NoteEvent& b) {
              if (a.start_sec != b.start_sec) return a.start_sec < b.start_sec;
              return a.midi_pitch < b.midi_pitch;
            });

  // Suppress weak harmonic ghost notes (+12/+19 semitones) common under
  // overdrive/distortion when a stronger fundamental attacks concurrently.
  // Relaxed threshold and tighter onset window preserve real chord voicings
  // and independently attacked upper tones.
  const double ghost_window = std::max(0.0, config.ghost_window_sec);
  const float ghost_ratio = std::max(0.0f, config.ghost_velocity_ratio);
  std::vector<uint8_t> keep(notes.size(), 1);
  std::size_t win_start = 0;
  for (std::size_t i = 0; i < notes.size(); ++i) {
    if (!keep[i]) continue;
    while (win_start < i &&
           notes[i].start_sec - notes[win_start].start_sec > ghost_window) {
      ++win_start;
    }
    for (std::size_t j = win_start; j < notes.size(); ++j) {
      if (notes[j].start_sec - notes[i].start_sec > ghost_window) break;
      if (i == j || !keep[j]) continue;
      const int diff = notes[i].midi_pitch - notes[j].midi_pitch;
      if ((diff == 12 || diff == 19) &&
          notes[i].velocity < ghost_ratio * notes[j].velocity) {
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

  // Stitch adjacent weak-onset +/-1..2 semitone steps into bent sustains.
  // Track active candidate indices so a short overlapping note never hides
  // an earlier longer note that still ends within the stitching window.
  if (config.include_pitch_bends) {
    std::vector<overtone::core::NoteEvent> stitched;
    std::vector<std::size_t> active;
    stitched.reserve(filtered.size());
    active.reserve(filtered.size());
    for (auto& cur : filtered) {
      std::size_t write_pos = 0;
      for (std::size_t idx : active) {
        if (cur.start_sec - stitched[idx].end_sec <= 0.04) {
          active[write_pos++] = idx;
        }
      }
      active.resize(write_pos);

      // Velocity also reflects the sustain. A soft note can still have a
      // clear attack, so check the onset head before treating it as a bend.
      const auto onset_frame = static_cast<std::size_t>(
          std::llround(cur.start_sec * config.frame_rate_hz));
      const float attack = out.onset[onset_frame * num_pitches +
          static_cast<std::size_t>(cur.midi_pitch - config.midi_offset)];
      const bool weak_attack = attack < config.onset_threshold + 0.10f;
      bool merged = false;
      for (auto it = active.rbegin(); it != active.rend(); ++it) {
        overtone::core::NoteEvent& prev = stitched[*it];
        const int semi = cur.midi_pitch - prev.midi_pitch;
        const double gap = cur.start_sec - prev.end_sec;
        if ((std::abs(semi) == 1 || std::abs(semi) == 2) && gap >= -0.03 &&
            gap <= 0.04 && weak_attack && cur.velocity < 0.72f &&
            cur.velocity <= prev.velocity) {
          const double target_cents = static_cast<double>(semi) * 100.0;
          if (prev.pitch_bends.empty() ||
              prev.pitch_bends.front().time_sec > prev.start_sec + 1e-6) {
            prev.pitch_bends.insert(
                prev.pitch_bends.begin(),
                overtone::core::PitchBendPoint{prev.start_sec, 0.0});
          }
          if (cur.pitch_bends.empty()) {
            prev.pitch_bends.push_back(
                overtone::core::PitchBendPoint{cur.start_sec, target_cents});
            prev.pitch_bends.push_back(
                overtone::core::PitchBendPoint{cur.end_sec, target_cents});
          } else {
            if (cur.pitch_bends.front().time_sec > cur.start_sec + 1e-6) {
              prev.pitch_bends.push_back(
                  overtone::core::PitchBendPoint{cur.start_sec, target_cents});
            }
            for (const auto& pb : cur.pitch_bends) {
              prev.pitch_bends.push_back(overtone::core::PitchBendPoint{
                  pb.time_sec, pb.cents + target_cents});
            }
            if (cur.pitch_bends.back().time_sec < cur.end_sec - 1e-6) {
              prev.pitch_bends.push_back(
                  overtone::core::PitchBendPoint{cur.end_sec, target_cents});
            }
          }
          std::stable_sort(prev.pitch_bends.begin(), prev.pitch_bends.end(),
                           [](const overtone::core::PitchBendPoint& a,
                              const overtone::core::PitchBendPoint& b) {
                             return a.time_sec < b.time_sec;
                           });
          const double prev_dur = std::max(0.0, prev.end_sec - prev.start_sec);
          const double cur_dur = std::max(0.0, cur.end_sec - cur.start_sec);
          const double total_dur = prev_dur + cur_dur;
          if (total_dur > 0.0) {
            prev.confidence = static_cast<float>(std::clamp(
                (static_cast<double>(prev.confidence) * prev_dur +
                 static_cast<double>(cur.confidence) * cur_dur) /
                    total_dur,
                0.0, 1.0));
          }
          prev.end_sec = std::max(prev.end_sec, cur.end_sec);
          merged = true;
          break;
        }
      }
      if (!merged) {
        active.push_back(stitched.size());
        stitched.push_back(std::move(cur));
      }
    }
    return stitched;
  }
  return filtered;
}

struct OnnxBasicPitchTranscriber::Impl {
#ifdef OVT_USE_ONNXRUNTIME
  overtone::core::OnnxSession runtime;
  std::string input_name;
  std::vector<std::string> output_names;
  std::size_t note_idx = 0;
  std::size_t onset_idx = 1;
  std::size_t contour_idx = 2;

  static std::shared_ptr<Impl> GetCached(const std::string& model_path,
                                         const BasicPitchConfig& config) {
    const std::string key =
        (overtone::core::IsOnnxCpuForced() ? "cpu:" : "auto:") +
        model_path + "|" + std::to_string(config.num_pitches) + "|" +
        std::to_string(config.contour_bins_per_semitone);
    static std::mutex cache_mutex;
    static std::unordered_map<std::string, std::shared_ptr<Impl>> cache;
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    auto created = std::make_shared<Impl>(model_path, config);
    cache.emplace(key, created);
    return created;
  }

  explicit Impl(const std::string& model_path, const BasicPitchConfig& config)
      : runtime("ovt_basic_pitch", model_path) {
    const auto& session = runtime.Metadata();
    Ort::AllocatorWithDefaultOptions allocator;
    if (session.GetInputCount() < 1) {
      throw overtone::core::OnnxModelError(false,
          "Basic Pitch ONNX model must expose at least 1 input");
    }
    input_name = session.GetInputNameAllocated(0, allocator).get();

    const std::size_t num_outputs = session.GetOutputCount();
    if (num_outputs < 3) {
      throw overtone::core::OnnxModelError(false,
          "Basic Pitch ONNX model must expose 3 outputs "
          "(note, onset, contour)");
    }
    output_names.reserve(num_outputs);
    for (std::size_t i = 0; i < num_outputs; ++i) {
      output_names.emplace_back(
          session.GetOutputNameAllocated(i, allocator).get());
    }

    bool matched_name = false;
    bool has_note = false;
    bool has_onset = false;
    bool has_contour = false;
    for (std::size_t i = 0; i < output_names.size(); ++i) {
      const std::string& name = output_names[i];
      if (name.find("onset") != std::string::npos) {
        onset_idx = i;
        has_onset = true;
      } else if (name.find("contour") != std::string::npos) {
        contour_idx = i;
        has_contour = true;
      } else if (name.find("note") != std::string::npos) {
        note_idx = i;
        has_note = true;
      }
    }
    matched_name = (has_note && has_onset && has_contour);
    if (!matched_name) {
      // Official Basic Pitch nmp.onnx exposes StatefulPartitionedCall:{0,1,2}
      // ordered as [contour (3*P), note (P), onset (P)].
      const int64_t expected_contour =
          static_cast<int64_t>(config.num_pitches) *
          static_cast<int64_t>(std::max(1, config.contour_bins_per_semitone));
      std::vector<std::size_t> pitch_heads;
      bool found_contour = false;
      for (std::size_t i = 0; i < num_outputs; ++i) {
        const auto shape =
            session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
        const int64_t last_dim = shape.empty() ? -1 : shape.back();
        if (last_dim == expected_contour && !found_contour) {
          contour_idx = i;
          found_contour = true;
        } else if (last_dim == static_cast<int64_t>(config.num_pitches)) {
          pitch_heads.push_back(i);
        }
      }
      if (found_contour && pitch_heads.size() >= 2) {
        std::size_t sp_note = pitch_heads[0];
        std::size_t sp_onset = pitch_heads[1];
        bool has_sp1 = false;
        bool has_sp2 = false;
        for (std::size_t idx : pitch_heads) {
          const std::string& nm = output_names[idx];
          if (nm == "StatefulPartitionedCall:1") {
            sp_note = idx;
            has_sp1 = true;
          } else if (nm == "StatefulPartitionedCall:2") {
            sp_onset = idx;
            has_sp2 = true;
          }
        }
        if (has_sp1 && has_sp2) {
          note_idx = sp_note;
          onset_idx = sp_onset;
        } else {
          note_idx = pitch_heads[0];
          onset_idx = pitch_heads[1];
        }
      }
    }
    if (note_idx == onset_idx || note_idx == contour_idx ||
        onset_idx == contour_idx) {
      throw overtone::core::OnnxModelError(false,
          "Basic Pitch ONNX output head indices must be distinct");
    }
  }
#endif
};

OnnxBasicPitchTranscriber::OnnxBasicPitchTranscriber(std::string model_path,
                                                     BasicPitchConfig config)
    : model_path_(std::move(model_path)), config_(std::move(config)) {}

OnnxBasicPitchTranscriber::~OnnxBasicPitchTranscriber() = default;

OnnxBasicPitchTranscriber::OnnxBasicPitchTranscriber(
    OnnxBasicPitchTranscriber&& other) noexcept
    : model_path_(std::move(other.model_path_)),
      config_(std::move(other.config_)),
      impl_(std::move(other.impl_)) {
}

OnnxBasicPitchTranscriber& OnnxBasicPitchTranscriber::operator=(
    OnnxBasicPitchTranscriber&& other) noexcept {
  if (this != &other) {
    model_path_ = std::move(other.model_path_);
    config_ = std::move(other.config_);
    impl_ = std::move(other.impl_);
  }
  return *this;
}

bool OnnxBasicPitchTranscriber::IsAvailable() {
#ifdef OVT_USE_ONNXRUNTIME
  return true;
#else
  return false;
#endif
}

std::string OnnxBasicPitchTranscriber::DetectExecutionProvider() {
  return overtone::core::DetectOnnxExecutionProvider();
}

bool OnnxBasicPitchTranscriber::IsGpuAvailable() {
  return overtone::core::IsOnnxGpuAvailable();
}

std::string OnnxBasicPitchTranscriber::ActiveProvider() const {
#ifdef OVT_USE_ONNXRUNTIME
  std::lock_guard<std::mutex> lock(impl_mutex_);
  if (impl_) return impl_->runtime.ActiveProvider();
#endif
  return "none";
}

std::string OnnxBasicPitchTranscriber::FallbackProvider() const {
#ifdef OVT_USE_ONNXRUNTIME
  std::lock_guard<std::mutex> lock(impl_mutex_);
  if (impl_) return impl_->runtime.FallbackProvider();
#endif
  return "none";
}

std::vector<overtone::core::NoteEvent> OnnxBasicPitchTranscriber::Transcribe(
    const overtone::core::AudioBuffer& audio,
    const std::string& instrument) const {
  return TranscribeWithProgress(audio, instrument, {});
}

std::vector<overtone::core::NoteEvent>
OnnxBasicPitchTranscriber::TranscribeWithProgress(
    const overtone::core::AudioBuffer& audio, const std::string& instrument,
    const std::function<void(int done, int total)>& on_progress) const try {
#ifndef OVT_USE_ONNXRUNTIME
  (void)audio;
  (void)instrument;
  (void)on_progress;
  throw overtone::core::OnnxModelError(false,
      "OnnxBasicPitchTranscriber is disabled; rebuild with "
      "-DOVERTONE_USE_ONNXRUNTIME=ON and -DONNXRUNTIME_ROOT=<path>");
#else
  if (model_path_.empty() || !std::filesystem::exists(model_path_)) {
    throw overtone::core::OnnxModelError(false,
        "Basic Pitch ONNX model not found: " + model_path_);
  }
  if (audio.empty() || audio.sample_rate <= 0) return {};

  constexpr int kBasicPitchSampleRate = 22050;
  overtone::core::AudioBuffer owned_mono;
  const overtone::core::AudioBuffer* mono_ptr = &audio;
  if (audio.channels != 1) {
    owned_mono = audio.ToMono();
    mono_ptr = &owned_mono;
  }
  if (mono_ptr->sample_rate != kBasicPitchSampleRate) {
    owned_mono =
        overtone::core::ResampleAudio(*mono_ptr, kBasicPitchSampleRate);
    mono_ptr = &owned_mono;
  }
  if (mono_ptr->empty()) return {};

  std::shared_ptr<Impl> impl;
  {
    std::lock_guard<std::mutex> lock(impl_mutex_);
    if (!impl_) {
      impl_ = Impl::GetCached(model_path_, config_);
    }
    impl = impl_;
  }

  const std::array<const char*, 1> input_names = {impl->input_name.c_str()};
  std::vector<const char*> output_names;
  output_names.reserve(impl->output_names.size());
  for (const auto& name : impl->output_names) {
    output_names.push_back(name.c_str());
  }
  const std::size_t note_idx = impl->note_idx;
  const std::size_t onset_idx = impl->onset_idx;
  const std::size_t contour_idx = impl->contour_idx;
  const std::size_t max_output_idx =
      std::max({note_idx, onset_idx, contour_idx});

  Ort::MemoryInfo mem_info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  // Integer-frame hop (86 * 256) avoids drift across Basic Pitch windows.
  constexpr std::size_t kWindowSamples = 43844u;
  constexpr std::size_t kHopSamples = 86u * 256u;
  const std::size_t total_samples = mono_ptr->samples.size();
  const std::size_t num_pitches = static_cast<std::size_t>(config_.num_pitches);
  const std::size_t contour_bins =
      num_pitches *
      static_cast<std::size_t>(std::max(1, config_.contour_bins_per_semitone));

  const int total_wins =
      (total_samples <= kWindowSamples)
          ? 1
          : static_cast<int>(1 + (total_samples - kWindowSamples +
                                  kHopSamples - 1u) /
                                     kHopSamples);
  const std::size_t est_frames =
      static_cast<std::size_t>(total_wins) * 90u + 172u;

  BasicPitchOutputs merged;
  merged.note.reserve(est_frames * num_pitches);
  merged.onset.reserve(est_frames * num_pitches);
  merged.contour.reserve(est_frames * contour_bins);

  std::vector<float> win(kWindowSamples, 0.0f);
  const std::array<int64_t, 3> win_shape = {
      1, static_cast<int64_t>(kWindowSamples), 1};
  int win_idx = 0;

  for (std::size_t start = 0; start < total_samples;
       start += kHopSamples, ++win_idx) {
    const std::size_t take = std::min(kWindowSamples, total_samples - start);
    std::copy_n(mono_ptr->samples.data() + start, take, win.data());
    if (take < kWindowSamples) {
      std::fill(win.begin() + static_cast<std::ptrdiff_t>(take), win.end(),
                0.0f);
    }
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info, win.data(), win.size(), win_shape.data(), win_shape.size());

    auto outputs = impl->runtime.Run(
        input_names.data(), &input_tensor, input_names.size(),
        output_names.data(), output_names.size());
    if (outputs.size() <= max_output_idx) {
      throw overtone::core::OnnxModelError(false,
          "Basic Pitch ONNX session returned fewer outputs than expected");
    }
    const auto note_info = outputs[note_idx].GetTensorTypeAndShapeInfo();
    const auto note_shape = note_info.GetShape();
    if (note_shape.size() < 2 || note_shape[note_shape.size() - 2] <= 0) {
      throw overtone::core::OnnxModelError(false,
          "Unexpected Basic Pitch note output tensor shape");
    }
    const std::size_t w_frames =
        static_cast<std::size_t>(note_shape[note_shape.size() - 2]);
    const std::size_t w_note_size = note_info.GetElementCount();
    const float* w_note_ptr = outputs[note_idx].GetTensorData<float>();
    const std::size_t w_onset_size =
        outputs[onset_idx].GetTensorTypeAndShapeInfo().GetElementCount();
    const float* w_onset_ptr = outputs[onset_idx].GetTensorData<float>();
    const std::size_t w_contour_size =
        outputs[contour_idx].GetTensorTypeAndShapeInfo().GetElementCount();
    const float* w_contour_ptr = outputs[contour_idx].GetTensorData<float>();

    const bool is_last = (start + kWindowSamples >= total_samples);
    const std::size_t quarter_frames = w_frames / 4;
    const std::size_t half_frames = std::max<std::size_t>(1, w_frames / 2);
    const std::size_t f_off =
        (start == 0) ? 0 : std::min(quarter_frames, w_frames - 1);
    std::size_t f_end = w_frames;
    if (!is_last) {
      f_end = (start == 0) ? std::max<std::size_t>(1, (3 * w_frames) / 4)
                           : (f_off + half_frames);
      f_end = std::max(f_off + 1, f_end);
    } else if (take < kWindowSamples) {
      const std::size_t valid_frames =
          (take * w_frames + kWindowSamples - 1) / kWindowSamples;
      f_end = std::min(w_frames, std::max(f_off, valid_frames));
    }
    f_end = std::min(w_frames, f_end);
    if (f_off < f_end) {
      if (w_note_ptr == nullptr || w_onset_ptr == nullptr ||
          w_note_size < f_end * num_pitches ||
          w_onset_size < f_end * num_pitches) {
        throw overtone::core::OnnxModelError(false,
            "Basic Pitch ONNX note/onset tensor smaller than expected shape");
      }
      merged.note.insert(merged.note.end(), w_note_ptr + f_off * num_pitches,
                         w_note_ptr + f_end * num_pitches);
      merged.onset.insert(merged.onset.end(), w_onset_ptr + f_off * num_pitches,
                          w_onset_ptr + f_end * num_pitches);
      if (w_contour_ptr != nullptr && w_contour_size >= f_end * contour_bins) {
        merged.contour.insert(merged.contour.end(),
                              w_contour_ptr + f_off * contour_bins,
                              w_contour_ptr + f_end * contour_bins);
      }
      merged.num_frames += static_cast<int>(f_end - f_off);
    }
    if (on_progress) {
      on_progress(win_idx + 1, total_wins);
    }
    if (is_last) break;
  }
  const BasicPitchConfig effective_config =
      ApplyCalibrationSidecar(model_path_, config_);
  return DecodeBasicPitchOutputs(merged, effective_config, instrument);
#endif
#ifdef OVT_USE_ONNXRUNTIME
} catch (const Ort::Exception& error) {
  throw overtone::core::OnnxModelError(false, error.what());
#endif
} catch (const std::filesystem::filesystem_error& error) {
  throw overtone::core::OnnxModelError(false, error.what());
}

}  // namespace overtone::transcription

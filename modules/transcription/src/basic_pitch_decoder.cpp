#include "overtone/transcription/basic_pitch_decoder.h"

#include "overtone/core/dsp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef OVT_USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace overtone::transcription {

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
  const int half_contour_win = std::max(1, bins_per_semi / 2);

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
        onset_frames.push_back(t);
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
        const int center_bin = p * bins_per_semi + bins_per_semi / 2;
        const int bin_lo = std::max(0, center_bin - half_contour_win);
        const int bin_hi = std::min(static_cast<int>(total_contour_bins) - 1,
                                    center_bin + half_contour_win);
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
          if (best_val > 0.0f) {
            const double cents =
                static_cast<double>(best_bin - center_bin) * cents_per_bin;
            if (std::abs(cents) > 1e-6) any_nonzero = true;
            bends.push_back(overtone::core::PitchBendPoint{
                static_cast<double>(t) * frame_dur_sec, cents});
          }
        }
        if (any_nonzero) {
          ev.pitch_bends = std::move(bends);
        }
      }

      notes.push_back(std::move(ev));
    }
  }

  std::sort(notes.begin(), notes.end(),
            [](const overtone::core::NoteEvent& a, const overtone::core::NoteEvent& b) {
              if (a.start_sec != b.start_sec) return a.start_sec < b.start_sec;
              return a.midi_pitch < b.midi_pitch;
            });
  return notes;
}

OnnxBasicPitchTranscriber::OnnxBasicPitchTranscriber(std::string model_path,
                                                     BasicPitchConfig config)
    : model_path_(std::move(model_path)), config_(std::move(config)) {}

bool OnnxBasicPitchTranscriber::IsAvailable() {
#ifdef OVT_USE_ONNXRUNTIME
  return true;
#else
  return false;
#endif
}

std::vector<overtone::core::NoteEvent> OnnxBasicPitchTranscriber::Transcribe(
    const overtone::core::AudioBuffer& audio, const std::string& instrument) const {
#ifndef OVT_USE_ONNXRUNTIME
  (void)audio;
  (void)instrument;
  throw std::runtime_error(
      "OnnxBasicPitchTranscriber is disabled; rebuild with "
      "-DOVERTONE_USE_ONNXRUNTIME=ON and -DONNXRUNTIME_ROOT=<path>");
#else
  if (model_path_.empty() || !std::filesystem::exists(model_path_)) {
    throw std::runtime_error("Basic Pitch ONNX model not found: " +
                             model_path_);
  }
  if (audio.empty() || audio.sample_rate <= 0) return {};

  constexpr int kBasicPitchSampleRate = 22050;
  const overtone::core::AudioBuffer mono_src =
      audio.channels == 1 ? audio : audio.ToMono();
  const overtone::core::AudioBuffer mono =
      (mono_src.sample_rate == kBasicPitchSampleRate)
          ? mono_src
          : overtone::core::ResampleAudio(mono_src, kBasicPitchSampleRate);
  if (mono.empty()) return {};

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ovt_basic_pitch");
  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(1);
#ifdef _WIN32
  const std::wstring wide_path = std::filesystem::path(model_path_).wstring();
  Ort::Session session(env, wide_path.c_str(), opts);
#else
  Ort::Session session(env, model_path_.c_str(), opts);
#endif

  Ort::AllocatorWithDefaultOptions allocator;
  const auto input_name_alloc = session.GetInputNameAllocated(0, allocator);
  const std::array<const char*, 1> input_names = {input_name_alloc.get()};

  const std::size_t num_outputs = session.GetOutputCount();
  if (num_outputs < 3) {
    throw std::runtime_error(
        "Basic Pitch ONNX model must expose 3 outputs (note, onset, contour)");
  }
  std::vector<Ort::AllocatedStringPtr> output_name_allocs;
  std::vector<const char*> output_names;
  output_name_allocs.reserve(num_outputs);
  output_names.reserve(num_outputs);
  for (std::size_t i = 0; i < num_outputs; ++i) {
    output_name_allocs.push_back(session.GetOutputNameAllocated(i, allocator));
    output_names.push_back(output_name_allocs.back().get());
  }

  std::size_t note_idx = 0;
  std::size_t onset_idx = 1;
  std::size_t contour_idx = 2;
  for (std::size_t i = 0; i < output_names.size(); ++i) {
    const std::string name(output_names[i]);
    if (name.find("onset") != std::string::npos) {
      onset_idx = i;
    } else if (name.find("contour") != std::string::npos) {
      contour_idx = i;
    } else if (name.find("note") != std::string::npos) {
      note_idx = i;
    }
  }
  if (note_idx == onset_idx || note_idx == contour_idx ||
      onset_idx == contour_idx) {
    throw std::runtime_error(
        "Basic Pitch ONNX output head indices must be distinct");
  }
  Ort::MemoryInfo mem_info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  // Sliding 43,844-sample window matching the Basic Pitch ONNX contract.
  constexpr std::size_t kWindowSamples = 43844u;
  constexpr std::size_t kHopSamples = kWindowSamples / 2u;
  const std::size_t total_samples = mono.samples.size();
  const std::size_t num_pitches = static_cast<std::size_t>(config_.num_pitches);
  const std::size_t contour_bins =
      num_pitches *
      static_cast<std::size_t>(std::max(1, config_.contour_bins_per_semitone));

  auto copy_tensor = [](const Ort::Value& tensor) {
    const auto info = tensor.GetTensorTypeAndShapeInfo();
    const std::size_t count = info.GetElementCount();
    const float* ptr = tensor.GetTensorData<float>();
    return std::vector<float>(ptr, ptr + count);
  };

  BasicPitchOutputs merged;
  for (std::size_t start = 0; start < total_samples; start += kHopSamples) {
    std::vector<float> win(kWindowSamples, 0.0f);
    const std::size_t take = std::min(kWindowSamples, total_samples - start);
    std::copy_n(mono.samples.data() + start, take, win.data());
    const std::array<int64_t, 3> win_shape = {
        1, static_cast<int64_t>(kWindowSamples), 1};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info, win.data(), win.size(), win_shape.data(), win_shape.size());

    auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(),
                               &input_tensor, input_names.size(),
                               output_names.data(), output_names.size());
    if (outputs.empty()) {
      throw std::runtime_error("Basic Pitch ONNX session returned no outputs");
    }
    const auto note_shape =
        outputs[note_idx].GetTensorTypeAndShapeInfo().GetShape();
    if (note_shape.size() < 2 || note_shape[note_shape.size() - 2] <= 0) {
      throw std::runtime_error(
          "Unexpected Basic Pitch note output tensor shape");
    }
    const std::size_t w_frames =
        static_cast<std::size_t>(note_shape[note_shape.size() - 2]);
    const std::vector<float> w_note = copy_tensor(outputs[note_idx]);
    const std::vector<float> w_onset = copy_tensor(outputs[onset_idx]);
    const std::vector<float> w_contour = copy_tensor(outputs[contour_idx]);

    const bool is_last = (start + kWindowSamples >= total_samples);
    const std::size_t f_off = (start == 0) ? 0 : (w_frames / 4);
    std::size_t f_end = w_frames;
    if (!is_last) {
      f_end = (start == 0) ? (3 * w_frames / 4) : (f_off + w_frames / 2);
    } else if (take < kWindowSamples) {
      const std::size_t valid_frames =
          (take * w_frames + kWindowSamples - 1) / kWindowSamples;
      f_end = std::min(w_frames, std::max(f_off, valid_frames));
    }
    f_end = std::min(w_frames, f_end);
    for (std::size_t f = f_off; f < f_end; ++f) {
      if (w_note.size() < (f + 1) * num_pitches ||
          w_onset.size() < (f + 1) * num_pitches) {
        throw std::runtime_error(
            "Basic Pitch ONNX note/onset tensor smaller than expected shape");
      }
      merged.note.insert(merged.note.end(), w_note.begin() + f * num_pitches,
                         w_note.begin() + (f + 1) * num_pitches);
      merged.onset.insert(merged.onset.end(), w_onset.begin() + f * num_pitches,
                          w_onset.begin() + (f + 1) * num_pitches);
      if (w_contour.size() >= (f + 1) * contour_bins) {
        merged.contour.insert(merged.contour.end(),
                              w_contour.begin() + f * contour_bins,
                              w_contour.begin() + (f + 1) * contour_bins);
      }
      ++merged.num_frames;
    }
    if (is_last) break;
  }
  return DecodeBasicPitchOutputs(merged, config_, instrument);
#endif
}

}  // namespace overtone::transcription

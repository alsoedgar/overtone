#include "overtone/transcription/midi_writer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace overtone::transcription {
namespace {

constexpr uint32_t kMaxMidiTick = 0x0FFFFFFFu;

// General MIDI programs are zero based on the wire. Reserve a channel for
// each sound so a vocal pitch bend cannot also detune the piano or bass.
constexpr std::array<uint8_t, 6> kPrograms = {
    0,   // Acoustic grand
    25,  // Steel-string acoustic guitar
    33,  // Fingered electric bass
    53,  // Voice oohs
    24,  // Nylon strings (ukulele approximation)
    0,   // Unclassified harmony
};

uint8_t InstrumentChannel(const std::string& name) {
  if (name == "piano") return 0;
  if (name == "guitar" || name == "dropd") return 1;
  if (name == "bass") return 2;
  if (name == "vocals") return 3;
  if (name == "ukulele") return 4;
  return 5;
}

uint32_t ToClampedTick(double raw_tick) {
  if (!std::isfinite(raw_tick) || raw_tick <= 0.0) return 0u;
  if (raw_tick >= static_cast<double>(kMaxMidiTick)) return kMaxMidiTick;
  return static_cast<uint32_t>(std::llround(raw_tick));
}

void AppendUint16Be(std::vector<uint8_t>& out, uint16_t value) {
  out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>(value & 0xFFu));
}

void AppendUint32Be(std::vector<uint8_t>& out, uint32_t value) {
  out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
  out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
  out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>(value & 0xFFu));
}

void AppendVlq(std::vector<uint8_t>& out, uint32_t value) {
  uint8_t buf[5];
  int count = 0;
  buf[count++] = static_cast<uint8_t>(value & 0x7Fu);
  while ((value >>= 7u) != 0) {
    buf[count++] = static_cast<uint8_t>((value & 0x7Fu) | 0x80u);
  }
  for (int i = count - 1; i >= 0; --i) {
    out.push_back(buf[i]);
  }
}

struct MidiEvent {
  uint32_t tick = 0;
  // Tie-break equal ticks: Note Off before bend reset, bend before Note On.
  int priority = 0;
  uint8_t status = 0;
  uint8_t data1 = 0;
  uint8_t data2 = 0;
  bool has_data2 = true;
};

void AppendPitchBend(std::vector<MidiEvent>& events, uint32_t tick,
                     int priority, uint8_t ch, uint16_t value14) {
  const uint16_t clamped = std::min<uint16_t>(value14, 16383u);
  events.push_back(MidiEvent{
      tick, priority, static_cast<uint8_t>(0xE0u | ch),
      static_cast<uint8_t>(clamped & 0x7Fu),
      static_cast<uint8_t>((clamped >> 7) & 0x7Fu), true});
}

}  // namespace

std::vector<uint8_t> RenderMidiBytes(
    const std::vector<overtone::core::NoteEvent>& notes,
    const MidiWriteOptions& options) {
  if (!std::isfinite(options.bpm) || options.bpm <= 0.0) {
    throw std::invalid_argument(
        "RenderMidiBytes: bpm must be finite and positive");
  }
  if (options.ticks_per_quarter == 0 || options.ticks_per_quarter > 32767) {
    throw std::invalid_argument(
        "RenderMidiBytes: ticks_per_quarter must be in [1, 32767]");
  }
  if (options.pitch_bend_range_semitones <= 0) {
    throw std::invalid_argument(
        "RenderMidiBytes: pitch_bend_range_semitones must be positive");
  }

  const uint8_t default_ch = static_cast<uint8_t>(options.channel & 0x0Fu);
  std::array<bool, 16> used_channels{};
  const double ticks_per_sec =
      (options.bpm / 60.0) * static_cast<double>(options.ticks_per_quarter);
  if (!std::isfinite(ticks_per_sec) || ticks_per_sec <= 0.0) {
    throw std::invalid_argument(
        "RenderMidiBytes: bpm produces non-finite ticks_per_sec");
  }

  std::vector<MidiEvent> events;
  events.reserve(notes.size() * 2);

  // Track active pitch-bend count so releasing one note does not flatten
  // another bent note still sounding on the same channel.
  std::array<std::vector<std::pair<uint32_t, int>>, 16> spans_by_channel;
  for (const auto& note : notes) {
    if (!std::isfinite(note.start_sec) || !std::isfinite(note.end_sec) ||
        note.end_sec <= note.start_sec) {
      continue;
    }
    const uint32_t start_tick = ToClampedTick(note.start_sec * ticks_per_sec);
    if (start_tick >= kMaxMidiTick) continue;
    const uint8_t ch = options.use_instrument_programs
                           ? InstrumentChannel(note.instrument)
                           : default_ch;
    used_channels[ch] = true;
    const uint32_t raw_end = ToClampedTick(note.end_sec * ticks_per_sec);
    const uint32_t end_tick =
        std::min<uint32_t>(kMaxMidiTick, std::max(start_tick + 1u, raw_end));

    const uint8_t pitch =
        static_cast<uint8_t>(std::clamp(note.midi_pitch, 0, 127));
    const float safe_vel =
        std::isfinite(note.velocity) ? std::clamp(note.velocity, 0.0f, 1.0f)
                                     : 0.8f;
    const uint8_t velocity = static_cast<uint8_t>(std::clamp<int>(
        static_cast<int>(std::llround(safe_vel * 127.0f)), 1, 127));

    events.push_back(MidiEvent{start_tick, 3, static_cast<uint8_t>(0x90u | ch),
                               pitch, velocity, true});
    events.push_back(MidiEvent{
        end_tick, 0, static_cast<uint8_t>(0x80u | ch), pitch, 0x00u, true});

    if (!note.pitch_bends.empty()) {
      const double max_cents =
          100.0 * static_cast<double>(options.pitch_bend_range_semitones);
      bool emitted_bend = false;
      for (const auto& pb : note.pitch_bends) {
        if (!std::isfinite(pb.time_sec) || !std::isfinite(pb.cents)) continue;
        const uint32_t raw_bend = ToClampedTick(pb.time_sec * ticks_per_sec);
        // Reset must remain the last pitch event for this note.
        const uint32_t bend_tick =
            std::clamp(raw_bend, start_tick, end_tick - 1u);
        const double norm = std::clamp(pb.cents / max_cents, -1.0, 1.0);
        const uint16_t val14 = static_cast<uint16_t>(std::clamp<std::int64_t>(
            std::llround(8192.0 + norm * 8191.0), 0, 16383));
        AppendPitchBend(events, bend_tick, 2, ch, val14);
        emitted_bend = true;
      }
      if (emitted_bend) {
        spans_by_channel[ch].emplace_back(start_tick, +1);
        spans_by_channel[ch].emplace_back(end_tick, -1);
      }
    }
  }
  if (events.empty()) used_channels[default_ch] = true;
  for (uint8_t ch = 0; ch < spans_by_channel.size(); ++ch) {
    auto& bend_spans = spans_by_channel[ch];
    if (bend_spans.empty()) continue;
    std::stable_sort(bend_spans.begin(), bend_spans.end(),
                     [](const auto& a, const auto& b) {
                       if (a.first != b.first) return a.first < b.first;
                       return a.second < b.second;
                     });
    int active_bends = 0;
    for (const auto& [tick, delta] : bend_spans) {
      active_bends += delta;
      if (delta < 0 && active_bends == 0) {
        AppendPitchBend(events, tick, 1, ch, 8192u);
      }
    }
  }

  std::stable_sort(events.begin(), events.end(),
                   [](const MidiEvent& a, const MidiEvent& b) {
                     if (a.tick != b.tick) return a.tick < b.tick;
                     return a.priority < b.priority;
                   });

  std::vector<uint8_t> track;
  const double raw_us = 60'000'000.0 / options.bpm;
  const uint32_t us_per_quarter =
      (!std::isfinite(raw_us) || raw_us >= static_cast<double>(0xFFFFFFu))
          ? 0xFFFFFFu
          : (raw_us <= 1.0 ? 1u : static_cast<uint32_t>(std::llround(raw_us)));

  // Tempo meta-event (FF 51 03 tt tt tt) at tick 0.
  AppendVlq(track, 0);
  track.push_back(0xFFu);
  track.push_back(0x51u);
  track.push_back(0x03u);
  track.push_back(static_cast<uint8_t>((us_per_quarter >> 16) & 0xFFu));
  track.push_back(static_cast<uint8_t>((us_per_quarter >> 8) & 0xFFu));
  track.push_back(static_cast<uint8_t>(us_per_quarter & 0xFFu));

  // Emit RPN 0,0 pitch-bend sensitivity when non-default range is used.
  for (uint8_t ch = 0; ch < spans_by_channel.size(); ++ch) {
    if (spans_by_channel[ch].empty() ||
        options.pitch_bend_range_semitones == 2) {
      continue;
    }
    const uint8_t cc_status = static_cast<uint8_t>(0xB0u | ch);
    const uint8_t semi = static_cast<uint8_t>(
        std::clamp(options.pitch_bend_range_semitones, 1, 127));
    const uint8_t rpn[6][2] = {{101u, 0u}, {100u, 0u},   {6u, semi},
                               {38u, 0u},  {101u, 127u}, {100u, 127u}};
    for (const auto& pair : rpn) {
      AppendVlq(track, 0);
      track.push_back(cc_status);
      track.push_back(pair[0]);
      track.push_back(pair[1]);
    }
  }

  // Program Change at tick 0, before the first notes on each channel.
  for (uint8_t ch = 0; ch < used_channels.size(); ++ch) {
    if (!used_channels[ch]) continue;
    AppendVlq(track, 0);
    track.push_back(static_cast<uint8_t>(0xC0u | ch));
    track.push_back(options.use_instrument_programs && ch < kPrograms.size()
                        ? kPrograms[ch]
                        : static_cast<uint8_t>(options.program & 0x7Fu));
  }

  uint32_t prev_tick = 0;
  for (const auto& ev : events) {
    const uint32_t delta = ev.tick - prev_tick;
    prev_tick = ev.tick;
    AppendVlq(track, delta);
    track.push_back(ev.status);
    track.push_back(ev.data1);
    if (ev.has_data2) track.push_back(ev.data2);
  }

  // End-of-track meta-event (FF 2F 00).
  AppendVlq(track, 0);
  track.push_back(0xFFu);
  track.push_back(0x2Fu);
  track.push_back(0x00u);

  std::vector<uint8_t> file_bytes;
  file_bytes.reserve(14 + 8 + track.size());
  file_bytes.insert(file_bytes.end(), {'M', 'T', 'h', 'd'});
  AppendUint32Be(file_bytes, 6u);
  AppendUint16Be(file_bytes, 0u);  // Format 0.
  AppendUint16Be(file_bytes, 1u);  // Single track.
  AppendUint16Be(file_bytes, options.ticks_per_quarter);

  file_bytes.insert(file_bytes.end(), {'M', 'T', 'r', 'k'});
  AppendUint32Be(file_bytes, static_cast<uint32_t>(track.size()));
  file_bytes.insert(file_bytes.end(), track.begin(), track.end());
  return file_bytes;
}

void WriteMidiFile(const std::string& path,
                   const std::vector<overtone::core::NoteEvent>& notes,
                   const MidiWriteOptions& options) {
  const std::vector<uint8_t> file_bytes = RenderMidiBytes(notes, options);
  const std::filesystem::path target_path(path);
  const std::filesystem::path tmp_path(path + ".tmp");
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      throw std::runtime_error("WriteMidiFile: failed to open output file: " +
                               path);
    }
    out.write(reinterpret_cast<const char*>(file_bytes.data()),
              static_cast<std::streamsize>(file_bytes.size()));
    out.flush();
    if (!out.good()) {
      throw std::runtime_error("WriteMidiFile: failed while writing file: " +
                               path);
    }
  }
  std::error_code ec;
  std::filesystem::rename(tmp_path, target_path, ec);
  if (ec) {
    std::filesystem::remove(target_path, ec);
    ec.clear();
    std::filesystem::rename(tmp_path, target_path, ec);
    if (ec) {
      std::error_code rm_ec;
      std::filesystem::remove(tmp_path, rm_ec);
      throw std::runtime_error("WriteMidiFile: failed to replace file: " +
                               path);
    }
  }
}

}  // namespace overtone::transcription

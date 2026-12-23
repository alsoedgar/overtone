#ifndef OVT_TRANSCRIPTION_MIDI_WRITER_H_
#define OVT_TRANSCRIPTION_MIDI_WRITER_H_


#include <cstdint>
#include <string>
#include <vector>

#include "overtone/core/types.h"

namespace overtone::transcription {

struct MidiWriteOptions {
  double bpm = 120.0;
  uint16_t ticks_per_quarter = 480;
  uint8_t channel = 0;
  uint8_t program = 0;
  int pitch_bend_range_semitones = 2;
  // Route tagged instruments to separate General MIDI channels. Leave off
  // for callers supplying their own single-channel program.
  bool use_instrument_programs = false;
};

// Renders a Standard MIDI File (Format 0, single track) into memory with a
// tempo meta-event, program change, Note On/Off, and optional Pitch Bend
// messages. Non-finite note/bend values are skipped and ticks are clamped to
// [0, 0x0FFFFFFF].
std::vector<uint8_t> RenderMidiBytes(
    const std::vector<overtone::core::NoteEvent>& notes,
    const MidiWriteOptions& options = {});

// Writes RenderMidiBytes output to path.
void WriteMidiFile(const std::string& path,
                   const std::vector<overtone::core::NoteEvent>& notes,
                   const MidiWriteOptions& options = {});

}  // namespace overtone::transcription

#endif  // OVT_TRANSCRIPTION_MIDI_WRITER_H_

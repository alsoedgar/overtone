#ifndef OVT_TRANSCRIPTION_MIDI_WRITER_H_
#define OVT_TRANSCRIPTION_MIDI_WRITER_H_

#include "overtone/core/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace overtone::transcription {

struct MidiWriteOptions {
  double bpm = 120.0;
  uint16_t ticks_per_quarter = 480;
  uint8_t channel = 0;
  uint8_t program = 0;
  int pitch_bend_range_semitones = 2;
};

// Writes a Standard MIDI File (Format 0, single track) with tempo meta-event,
// program change, Note On/Off, and optional Pitch Bend messages.
void WriteMidiFile(const std::string& path,
                   const std::vector<overtone::core::NoteEvent>& notes,
                   const MidiWriteOptions& options = {});

}  // namespace overtone::transcription

#endif  // OVT_TRANSCRIPTION_MIDI_WRITER_H_

#ifndef OVT_NOTATION_MUSICXML_WRITER_H_
#define OVT_NOTATION_MUSICXML_WRITER_H_


#include <string>
#include <vector>

#include "overtone/core/types.h"
#include "overtone/notation/chord_estimator.h"
#include "overtone/notation/quantizer.h"
#include "overtone/notation/tab_solver.h"

namespace overtone::notation {

struct MusicXmlOptions {
  std::string title = "Overtone Transcription";
  std::string part_name = "Guitar";
  bool include_tab = true;
  Tuning tuning = GuitarStandardTuning();
  bool include_chords = false;
  std::vector<ChordEvent> chords;
  // Optional beat timestamps (seconds) for piecewise-linear chord placement
  // matching the quantizer. Falls back to constant score.bpm when empty.
  std::vector<double> beats_sec;
};

// Renders a quantized score and optional tablature positions as MusicXML 4.0.
std::string RenderMusicXml(
    const QuantizedScore& score,
    const std::vector<overtone::core::TabNote>& tab_notes,
    const MusicXmlOptions& options = {});

// Writes RenderMusicXml output to path. Returns true on success.
bool WriteMusicXml(const std::string& path, const QuantizedScore& score,
                   const std::vector<overtone::core::TabNote>& tab_notes,
                   const MusicXmlOptions& options = {});

}  // namespace overtone::notation

#endif  // OVT_NOTATION_MUSICXML_WRITER_H_

#ifndef MNA_NOTATION_MUSICXML_WRITER_H_
#define MNA_NOTATION_MUSICXML_WRITER_H_

#include "mna/core/types.h"
#include "mna/notation/quantizer.h"
#include "mna/notation/tab_solver.h"

#include <string>
#include <vector>

namespace mna::notation {

struct MusicXmlOptions {
  std::string title = "MusicNoteAI Transcription";
  std::string part_name = "Guitar";
  bool include_tab = true;
  Tuning tuning = GuitarStandardTuning();
};

// Renders a quantized score and optional tablature positions as MusicXML 4.0.
std::string RenderMusicXml(const QuantizedScore& score,
                           const std::vector<mna::core::TabNote>& tab_notes,
                           const MusicXmlOptions& options = {});

// Writes RenderMusicXml output to path. Returns true on success.
bool WriteMusicXml(const std::string& path, const QuantizedScore& score,
                   const std::vector<mna::core::TabNote>& tab_notes,
                   const MusicXmlOptions& options = {});

}  // namespace mna::notation

#endif  // MNA_NOTATION_MUSICXML_WRITER_H_

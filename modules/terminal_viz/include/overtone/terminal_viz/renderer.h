#ifndef OVT_TERMINAL_VIZ_RENDERER_H_
#define OVT_TERMINAL_VIZ_RENDERER_H_

#include "overtone/analysis/types.h"

#include <string>

namespace overtone::terminal_viz {

struct RenderOptions {
  int width_cols = 80;
  bool use_ansi = true;
  bool use_utf8 = true;
  bool show_spectrum = true;
  bool show_stems = true;
  bool show_frequencies = true;
  bool show_tab = true;
};

std::string RenderSnapshotFrame(const overtone::analysis::AnalysisSnapshot& snap,
                                const RenderOptions& options = {});

}  // namespace overtone::terminal_viz

#endif  // OVT_TERMINAL_VIZ_RENDERER_H_

#include "overtone/notation/ascii_tab.h"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <string>
#include <vector>

namespace overtone::notation {
namespace {

std::vector<std::string> BuildStringLabels(const Tuning& tuning) {
  const std::size_t n = tuning.open_midi.size();
  std::vector<std::string> labels(n);
  std::size_t max_len = 1;

  for (std::size_t i = 0; i < n; ++i) {
    labels[i] = overtone::core::PitchClassName(tuning.open_midi[i], false);
    // Lowercase high E4 (or the higher octave of duplicate string letters) to
    // match conventional guitar tablature labels (e, B, G, D, A, E).
    const bool high_e = (i == 0 && tuning.open_midi[i] >= 64 &&
                         labels[i] == "E" && n >= 6);
    bool has_lower_duplicate = false;
    for (std::size_t j = 0; j < n; ++j) {
      if (j == i) continue;
      if (overtone::core::PitchClassName(tuning.open_midi[j], false) == labels[i] &&
          tuning.open_midi[j] < tuning.open_midi[i]) {
        has_lower_duplicate = true;
        break;
      }
    }
    if ((high_e || has_lower_duplicate) && !labels[i].empty()) {
      labels[i][0] = static_cast<char>(std::tolower(
          static_cast<unsigned char>(labels[i][0])));
    }
    max_len = std::max(max_len, labels[i].size());
  }

  for (auto& label : labels) {
    while (label.size() < max_len) label.push_back(' ');
  }
  return labels;
}

}  // namespace

std::string RenderAsciiTab(const std::vector<overtone::core::TabNote>& tab_notes,
                           const Tuning& tuning, int divisions,
                           int beats_per_measure, int chars_per_measure) {
  const std::size_t num_strings = tuning.open_midi.size();
  if (num_strings == 0) return {};

  const int safe_div = std::max(1, divisions);
  const int safe_bpm = std::max(1, beats_per_measure);
  const int ticks_per_measure = std::max(1, safe_div * safe_bpm);
  const int measure_width = std::max(4, chars_per_measure);

  int max_tick = 0;
  for (const auto& tn : tab_notes) {
    max_tick = std::max(max_tick, std::max(0, tn.tick));
  }
  const int num_measures =
      tab_notes.empty() ? 1 : (max_tick / ticks_per_measure + 1);

  const std::vector<std::string> labels = BuildStringLabels(tuning);
  const int label_width = static_cast<int>(labels[0].size());
  constexpr int kTargetLineWidth = 80;
  const int measures_per_line = std::max(
      1, (kTargetLineWidth - label_width - 2) / (measure_width + 1));

  std::vector<std::vector<std::string>> grid(
      static_cast<std::size_t>(num_measures),
      std::vector<std::string>(num_strings, std::string(
                                                static_cast<std::size_t>(measure_width),
                                                '-')));

  for (const auto& tn : tab_notes) {
    const int s_idx = tn.string_number - 1;
    if (s_idx < 0 || static_cast<std::size_t>(s_idx) >= num_strings) continue;
    const int tick = std::max(0, tn.tick);
    const int m_idx = tick / ticks_per_measure;
    if (m_idx < 0 || m_idx >= num_measures) continue;
    const int local_tick = tick - m_idx * ticks_per_measure;
    const std::string fret_str = std::to_string(std::max(0, tn.fret));
    int col = (local_tick * measure_width) / ticks_per_measure;
    const int max_col = std::max(0, measure_width - static_cast<int>(fret_str.size()));
    col = std::clamp(col, 0, max_col);

    auto& row = grid[static_cast<std::size_t>(m_idx)]
                    [static_cast<std::size_t>(s_idx)];
    for (std::size_t k = 0; k < fret_str.size(); ++k) {
      row[static_cast<std::size_t>(col) + k] = fret_str[k];
    }
  }

  std::ostringstream out;
  for (int start_m = 0; start_m < num_measures; start_m += measures_per_line) {
    if (start_m > 0) out << "\n";
    const int end_m = std::min(num_measures, start_m + measures_per_line);
    for (std::size_t s = 0; s < num_strings; ++s) {
      out << labels[s] << '|';
      for (int m = start_m; m < end_m; ++m) {
        out << grid[static_cast<std::size_t>(m)][s] << '|';
      }
      out << "\n";
    }
  }
  return out.str();
}

}  // namespace overtone::notation

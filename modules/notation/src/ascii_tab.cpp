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
      if (overtone::core::PitchClassName(tuning.open_midi[j], false) ==
              labels[i] &&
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

std::string RenderAsciiTab(
    const std::vector<overtone::core::TabNote>& tab_notes, const Tuning& tuning,
    int divisions, int beats_per_measure, int chars_per_measure) {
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
      std::vector<std::string>(
          num_strings,
          std::string(static_cast<std::size_t>(measure_width), '-')));

  for (const auto& tn : tab_notes) {
    const int s_idx = tn.string_number - 1;
    if (s_idx < 0 || static_cast<std::size_t>(s_idx) >= num_strings) continue;
    const int tick = std::max(0, tn.tick);
    const int m_idx = tick / ticks_per_measure;
    if (m_idx < 0 || m_idx >= num_measures) continue;
    const int local_tick = tick - m_idx * ticks_per_measure;
    const std::string fret_str = std::to_string(std::max(0, tn.fret));
    int col = (local_tick * measure_width) / ticks_per_measure;
    const int max_col =
        std::max(0, measure_width - static_cast<int>(fret_str.size()));
    col = std::clamp(col, 0, max_col);

    auto& row = grid[static_cast<std::size_t>(m_idx)]
                    [static_cast<std::size_t>(s_idx)];
    const int len = static_cast<int>(fret_str.size());
    int placed = -1;
    for (int d = 0; d < measure_width && placed < 0; ++d) {
      for (int sign : {1, -1}) {
        if (d == 0 && sign == -1) continue;
        const int cand = col + sign * d;
        if (cand < 0 || cand + len > measure_width) continue;
        bool free_slot = true;
        for (int k = 0; k < len; ++k) {
          if (row[static_cast<std::size_t>(cand + k)] != '-') {
            free_slot = false;
            break;
          }
        }
        if (free_slot) {
          placed = cand;
          break;
        }
      }
    }
    if (placed < 0) placed = col;
    for (std::size_t k = 0; k < fret_str.size(); ++k) {
      row[static_cast<std::size_t>(placed) + k] = fret_str[k];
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

std::string RenderScrollingAsciiTab(
    const std::vector<overtone::core::TabNote>& tab_notes,
    const Tuning& tuning, int divisions, int beats_per_measure,
    const ScrollingTabOptions& options) {
  const std::size_t num_strings = tuning.open_midi.size();
  if (num_strings == 0) return {};

  const int safe_div = std::max(1, divisions);
  const int safe_bpm = std::max(1, beats_per_measure);
  const int ticks_per_measure = std::max(1, safe_div * safe_bpm);
  const int start_tick = std::max(0, options.start_tick);
  const int window_ticks = std::max(1, options.window_ticks);
  const int end_tick = start_tick + window_ticks;
  const int max_width = std::max(1, options.max_width_chars);

  const std::vector<std::string> labels = BuildStringLabels(tuning);
  const int label_width = static_cast<int>(labels[0].size());
  const int chrome_width = label_width + 2;  // "<label>|" + trailing "|".
  if (max_width <= chrome_width) {
    std::ostringstream tiny;
    if (options.show_beat_ruler) {
      tiny << std::string(static_cast<std::size_t>(max_width), ' ') << "\n";
    }
    for (std::size_t s = 0; s < num_strings; ++s) {
      std::string line = labels[s] + '|';
      if (static_cast<int>(line.size()) > max_width) {
        line.resize(static_cast<std::size_t>(max_width));
      }
      tiny << line << "\n";
    }
    return tiny.str();
  }

  const int body_budget = max_width - chrome_width;

  // Deduplicate simultaneous notes on the same string by highest velocity.
  struct CellNote {
    int fret = 0;
    float velocity = -1.0f;
  };
  std::vector<std::vector<CellNote>> notes_at(
      static_cast<std::size_t>(window_ticks),
      std::vector<CellNote>(num_strings, {-1, -1.0f}));
  std::vector<bool> tick_has_note(static_cast<std::size_t>(window_ticks),
                                  false);
  std::vector<int> tick_digit_w(static_cast<std::size_t>(window_ticks), 1);

  for (const auto& tn : tab_notes) {
    if (tn.tick < start_tick || tn.tick >= end_tick) continue;
    const int s_idx = tn.string_number - 1;
    if (s_idx < 0 || static_cast<std::size_t>(s_idx) >= num_strings) continue;
    const auto local = static_cast<std::size_t>(tn.tick - start_tick);
    auto& cell = notes_at[local][static_cast<std::size_t>(s_idx)];
    if (cell.fret < 0 || tn.velocity >= cell.velocity) {
      cell.fret = std::max(0, tn.fret);
      cell.velocity = tn.velocity;
      tick_has_note[local] = true;
      const int digits = static_cast<int>(std::to_string(cell.fret).size());
      tick_digit_w[local] = std::max(tick_digit_w[local], digits);
    }
  }

  auto is_bar_before = [&](int local_tick) -> bool {
    return local_tick > 0 &&
           ((start_tick + local_tick) % ticks_per_measure == 0);
  };

  int num_bars = 0;
  std::vector<int> sep_w(static_cast<std::size_t>(window_ticks), 0);
  int min_total_with_sep = 0;
  int min_total_no_sep = 0;
  for (int i = 0; i < window_ticks; ++i) {
    if (is_bar_before(i)) ++num_bars;
    const auto ui = static_cast<std::size_t>(i);
    if (i + 1 < window_ticks && !is_bar_before(i + 1) && tick_has_note[ui] &&
        tick_has_note[ui + 1]) {
      bool shared_string = false;
      for (std::size_t s = 0; s < num_strings; ++s) {
        if (notes_at[ui][s].fret >= 0 && notes_at[ui + 1][s].fret >= 0) {
          shared_string = true;
          break;
        }
      }
      if (shared_string || tick_digit_w[ui] > 1 || tick_digit_w[ui + 1] > 1) {
        sep_w[ui] = 1;
      }
    }
    min_total_no_sep += tick_digit_w[ui];
    min_total_with_sep += tick_digit_w[ui] + sep_w[ui];
  }
  min_total_no_sep += num_bars;
  min_total_with_sep += num_bars;

  std::vector<int> tick_col(static_cast<std::size_t>(window_ticks), 0);
  std::vector<int> bar_cols;
  int body_width = 0;
  std::vector<std::string> rows;
  std::vector<std::vector<bool>> occupied;

  auto init_grid = [&](int w) {
    body_width = w;
    rows.assign(num_strings, std::string(static_cast<std::size_t>(w), '-'));
    occupied.assign(num_strings,
                    std::vector<bool>(static_cast<std::size_t>(w), false));
  };

  if (min_total_with_sep <= body_budget || min_total_no_sep <= body_budget) {
    const bool keep_sep = (min_total_with_sep <= body_budget);
    int base_w = 1;
    for (int cand = 3; cand >= 2; --cand) {
      int total = num_bars;
      for (int i = 0; i < window_ticks; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        const int need = tick_digit_w[ui] + (keep_sep ? sep_w[ui] : 0);
        total += std::max(cand, need);
      }
      if (total <= body_budget) {
        base_w = cand;
        break;
      }
    }

    int col = 0;
    for (int i = 0; i < window_ticks; ++i) {
      if (is_bar_before(i)) {
        bar_cols.push_back(col++);
      }
      const auto ui = static_cast<std::size_t>(i);
      tick_col[ui] = col;
      const int need = tick_digit_w[ui] + (keep_sep ? sep_w[ui] : 0);
      col += std::max(base_w, need);
    }
    init_grid(col);
    for (int bc : bar_cols) {
      for (std::size_t s = 0; s < num_strings; ++s) {
        rows[s][static_cast<std::size_t>(bc)] = '|';
        occupied[s][static_cast<std::size_t>(bc)] = true;
      }
    }
    for (int i = 0; i < window_ticks; ++i) {
      const auto ui = static_cast<std::size_t>(i);
      if (!tick_has_note[ui]) continue;
      const int c0 = tick_col[ui];
      for (std::size_t s = 0; s < num_strings; ++s) {
        if (notes_at[ui][s].fret < 0) continue;
        const std::string fret_str = std::to_string(notes_at[ui][s].fret);
        for (std::size_t k = 0; k < fret_str.size(); ++k) {
          const auto c = static_cast<std::size_t>(c0) + k;
          rows[s][c] = fret_str[k];
          occupied[s][c] = true;
        }
      }
    }
  } else {
    init_grid(body_budget);
    std::vector<bool> is_bar(static_cast<std::size_t>(body_budget), false);
    for (int i = 0; i < window_ticks; ++i) {
      const int prop = std::clamp(
          (i * body_budget) / window_ticks, 0, body_budget - 1);
      tick_col[static_cast<std::size_t>(i)] = prop;
      if (is_bar_before(i) && body_budget >= 4 &&
          !is_bar[static_cast<std::size_t>(prop)]) {
        is_bar[static_cast<std::size_t>(prop)] = true;
        bar_cols.push_back(prop);
        for (std::size_t s = 0; s < num_strings; ++s) {
          rows[s][static_cast<std::size_t>(prop)] = '|';
          occupied[s][static_cast<std::size_t>(prop)] = true;
        }
      }
    }

    auto can_place = [&](std::size_t s, int pos, int len,
                         bool require_pad) -> bool {
      if (pos < 0 || pos + len > body_width) return false;
      for (int k = 0; k < len; ++k) {
        if (occupied[s][static_cast<std::size_t>(pos + k)]) return false;
      }
      if (require_pad) {
        if (pos > 0 && rows[s][static_cast<std::size_t>(pos - 1)] != '-' &&
            rows[s][static_cast<std::size_t>(pos - 1)] != '|') {
          return false;
        }
        if (pos + len < body_width &&
            rows[s][static_cast<std::size_t>(pos + len)] != '-' &&
            rows[s][static_cast<std::size_t>(pos + len)] != '|') {
          return false;
        }
      }
      return true;
    };

    for (int i = 0; i < window_ticks; ++i) {
      const auto ui = static_cast<std::size_t>(i);
      if (!tick_has_note[ui]) continue;
      const int desired = tick_col[ui];
      for (std::size_t s = 0; s < num_strings; ++s) {
        if (notes_at[ui][s].fret < 0) continue;
        const std::string fret_str = std::to_string(notes_at[ui][s].fret);
        const int len = static_cast<int>(fret_str.size());
        int placed = -1;
        // Prefer a padded slot first so adjacent fret digits stay readable.
        for (int pass = 0; pass < 2 && placed < 0; ++pass) {
          const bool need_pad = (pass == 0);
          for (int delta = 0; delta < body_width; ++delta) {
            if (can_place(s, desired + delta, len, need_pad)) {
              placed = desired + delta;
              break;
            }
            if (delta > 0 && can_place(s, desired - delta, len, need_pad)) {
              placed = desired - delta;
              break;
            }
          }
        }
        if (placed >= 0) {
          for (int k = 0; k < len; ++k) {
            const auto c = static_cast<std::size_t>(placed + k);
            rows[s][c] = fret_str[static_cast<std::size_t>(k)];
            occupied[s][c] = true;
          }
        }
      }
    }
  }

  const int playhead_col =
      (options.playhead_tick >= start_tick && options.playhead_tick < end_tick)
          ? tick_col[static_cast<std::size_t>(options.playhead_tick -
                                              start_tick)]
          : -1;

  std::ostringstream out;
  const std::string pad_prefix(static_cast<std::size_t>(label_width), ' ');

  if (options.show_beat_ruler) {
    std::string ruler(static_cast<std::size_t>(body_width), ' ');
    for (int bc : bar_cols) {
      if (bc >= 0 && bc < body_width) {
        ruler[static_cast<std::size_t>(bc)] = '|';
      }
    }
    for (int i = 0; i < window_ticks; ++i) {
      const int abs_tick = start_tick + i;
      if (abs_tick % safe_div != 0) continue;
      const int beat_num = ((abs_tick / safe_div) % safe_bpm) + 1;
      const std::string label = std::to_string(beat_num);
      const int col = tick_col[static_cast<std::size_t>(i)];
      bool fits =
          (col >= 0 && col + static_cast<int>(label.size()) <= body_width);
      if (fits) {
        for (std::size_t k = 0; k < label.size(); ++k) {
          if (ruler[static_cast<std::size_t>(col) + k] != ' ') {
            fits = false;
            break;
          }
        }
      }
      if (fits) {
        for (std::size_t k = 0; k < label.size(); ++k) {
          ruler[static_cast<std::size_t>(col) + k] = label[k];
        }
      }
    }
    out << pad_prefix << '|' << ruler << "|\n";
  }

  for (std::size_t s = 0; s < num_strings; ++s) {
    out << labels[s] << '|';
    if (options.use_ansi && playhead_col >= 0 && playhead_col < body_width) {
      const auto p = static_cast<std::size_t>(playhead_col);
      out << rows[s].substr(0, p) << "\x1b[7m" << rows[s][p] << "\x1b[0m"
          << rows[s].substr(p + 1);
    } else {
      out << rows[s];
    }
    out << "|\n";
  }

  if (playhead_col >= 0 && playhead_col < body_width) {
    const auto p = static_cast<std::size_t>(playhead_col);
    out << pad_prefix << '|';
    out << std::string(p, ' ');
    if (options.use_ansi) {
      out << "\x1b[1;33m^\x1b[0m";
    } else {
      out << '^';
    }
    out << std::string(static_cast<std::size_t>(body_width) - p - 1, ' ')
        << "|\n";
  }

  return out.str();
}

}  // namespace overtone::notation

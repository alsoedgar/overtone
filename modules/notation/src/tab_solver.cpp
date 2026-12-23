#include "overtone/notation/tab_solver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace overtone::notation {
namespace {

constexpr double kTieBreakPenalty = 1000.0;
constexpr std::size_t kMaxRawStates = 4096;

struct StringFret {
  int string_idx = 0;  // 0-based index into Tuning::open_midi.
  int fret = 0;
  int midi_pitch = 60;
};

struct SolverNote {
  int midi_pitch = 60;
  int start_tick = 0;
  int duration_ticks = 1;
  float velocity = 0.8f;
  bool tie_start = false;
  bool tie_stop = false;
};

struct ChordState {
  std::vector<StringFret> pos;  // Aligned with orig_indices.
  std::vector<std::size_t> orig_indices;
  double unary_cost = 0.0;
  double anchor_fret = 0.0;
  double mean_string_idx = 0.0;
  bool has_fretted = false;
};

int FoldPitchIntoRange(int midi_pitch, int min_midi, int max_midi) {
  int folded = midi_pitch;
  while (folded < min_midi && folded + 12 <= max_midi) folded += 12;
  while (folded > max_midi && folded - 12 >= min_midi) folded -= 12;
  if (folded < min_midi || folded > max_midi) {
    folded = std::clamp(folded, min_midi, max_midi);
  }
  return folded;
}

std::vector<StringFret> GetCandidates(int midi_pitch, const Tuning& tuning,
                                      int min_midi, int max_midi) {
  std::vector<StringFret> cands;
  auto collect = [&](int pitch) {
    cands.clear();
    for (int s = 0; s < static_cast<int>(tuning.open_midi.size()); ++s) {
      const int fret = pitch - tuning.open_midi[static_cast<std::size_t>(s)];
      if (fret >= 0 && fret <= tuning.max_fret) {
        cands.push_back(StringFret{s, fret, pitch});
      }
    }
  };

  collect(midi_pitch);
  if (cands.empty()) {
    const int folded = FoldPitchIntoRange(midi_pitch, min_midi, max_midi);
    collect(folded);
  }

  std::sort(cands.begin(), cands.end(),
            [](const StringFret& a, const StringFret& b) {
              if (a.fret != b.fret) return a.fret < b.fret;
              if (a.fret >= 5 && b.fret >= 5) {
                const bool a_mid = a.string_idx >= 1 && a.string_idx <= 2;
                const bool b_mid = b.string_idx >= 1 && b.string_idx <= 2;
                if (a_mid != b_mid) return a_mid;
              }
              return a.string_idx < b.string_idx;
            });
  return cands;
}

ChordState ScoreState(const std::vector<StringFret>& pos,
                      const TabSolverConfig& config) {
  ChordState state;
  state.pos = pos;
  if (pos.empty()) return state;

  int min_fretted = std::numeric_limits<int>::max();
  int max_fretted = -1;
  double fretted_sum = 0.0;
  int fretted_count = 0;
  int open_count = 0;
  int min_str = std::numeric_limits<int>::max();
  int max_str = -1;
  double str_sum = 0.0;
  double high_fret_cost = 0.0;

  for (const auto& sf : pos) {
    min_str = std::min(min_str, sf.string_idx);
    max_str = std::max(max_str, sf.string_idx);
    str_sum += static_cast<double>(sf.string_idx);
    if (sf.fret == 0) {
      ++open_count;
    } else {
      min_fretted = std::min(min_fretted, sf.fret);
      max_fretted = std::max(max_fretted, sf.fret);
      fretted_sum += static_cast<double>(sf.fret);
      ++fretted_count;
      // Prefer playable lower positions (frets 0-5) over unnecessary
      // high-neck fingerings on thicker strings, while softening the high-e
      // bias on mid/high fretted notes (fret >= 5) so melodies spread
      // naturally across strings 1-3.
      const double f = static_cast<double>(sf.fret);
      const double string_weight =
          (sf.fret >= 5)
              ? 1.0 + 0.03 * static_cast<double>(sf.string_idx)
              : 1.0 + 0.12 * static_cast<double>(sf.string_idx);
      double pos_cost = config.high_fret_weight * f * string_weight;
      if (f > 5.0) {
        pos_cost += 0.08 * (f - 5.0) * (f - 5.0);
      }
      if (f > 10.0) {
        pos_cost += 0.15 * (f - 10.0) * (f - 10.0);
      }
      high_fret_cost += pos_cost;
    }
  }

  double span_cost = 0.0;
  if (fretted_count > 0) {
    state.has_fretted = true;
    state.anchor_fret = fretted_sum / static_cast<double>(fretted_count);
    const double span = static_cast<double>(max_fretted - min_fretted);
    span_cost = config.fret_span_weight * span;
    if (span > config.comfort_span) {
      span_cost += config.stretch_penalty * (span - config.comfort_span);
    }
  }

  const double open_cost =
      config.open_string_bonus * static_cast<double>(open_count);
  const double internal_gaps =
      static_cast<double>(std::max(0, (max_str - min_str + 1) -
                                          static_cast<int>(pos.size())));
  state.mean_string_idx = str_sum / static_cast<double>(pos.size());
  state.unary_cost =
      span_cost + high_fret_cost + open_cost + 0.2 * internal_gaps;
  return state;
}

std::vector<ChordState> GenerateChordStates(
    const std::vector<SolverNote>& group, const Tuning& tuning,
    const TabSolverConfig& config, int min_midi, int max_midi) {
  const std::size_t n = group.size();
  const std::size_t num_strings = tuning.open_midi.size();
  std::vector<std::vector<StringFret>> per_note(n);
  for (std::size_t i = 0; i < n; ++i) {
    per_note[i] =
        GetCandidates(group[i].midi_pitch, tuning, min_midi, max_midi);
  }

  // Order DFS by fewest candidates first (MRV) to find compact states quickly.
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return per_note[a].size() < per_note[b].size();
  });

  std::vector<ChordState> states;
  std::vector<StringFret> current(n);
  std::vector<bool> used_string(num_strings, false);
  int best_span = std::numeric_limits<int>::max();

  auto dfs = [&](auto&& self, std::size_t depth, int min_f, int max_f) -> void {
    if (states.size() >= kMaxRawStates) return;
    if (depth == n) {
      ChordState s = ScoreState(current, config);
      s.orig_indices.resize(n);
      std::iota(s.orig_indices.begin(), s.orig_indices.end(), 0);
      if (s.has_fretted) {
        best_span = std::min(best_span, max_f - min_f);
      } else {
        best_span = 0;
      }
      states.push_back(std::move(s));
      return;
    }

    const std::size_t note_idx = order[depth];
    for (const auto& sf : per_note[note_idx]) {
      if (used_string[static_cast<std::size_t>(sf.string_idx)]) continue;
      int next_min = min_f;
      int next_max = max_f;
      if (sf.fret > 0) {
        next_min = std::min(next_min, sf.fret);
        next_max = std::max(next_max, sf.fret);
        if (best_span < std::numeric_limits<int>::max() &&
            (next_max - next_min) > best_span + 6) {
          continue;
        }
      }
      used_string[static_cast<std::size_t>(sf.string_idx)] = true;
      current[note_idx] = sf;
      self(self, depth + 1, next_min, next_max);
      used_string[static_cast<std::size_t>(sf.string_idx)] = false;
      if (states.size() >= kMaxRawStates) return;
    }
  };

  dfs(dfs, 0, std::numeric_limits<int>::max(), -1);

  // Fallback when no full distinct-string assignment exists: greedily keep as
  // many unique-string notes as possible so the chord is not dropped.
  if (states.empty()) {
    std::vector<StringFret> fallback;
    std::vector<std::size_t> fallback_indices;
    std::vector<bool> used(num_strings, false);
    for (std::size_t i = 0; i < n; ++i) {
      for (const auto& sf : per_note[i]) {
        if (!used[static_cast<std::size_t>(sf.string_idx)]) {
          used[static_cast<std::size_t>(sf.string_idx)] = true;
          fallback.push_back(sf);
          fallback_indices.push_back(i);
          break;
        }
      }
    }
    if (!fallback.empty()) {
      ChordState s = ScoreState(fallback, config);
      s.orig_indices = std::move(fallback_indices);
      states.push_back(std::move(s));
    }
    return states;
  }

  std::sort(states.begin(), states.end(),
            [](const ChordState& a, const ChordState& b) {
              return a.unary_cost < b.unary_cost;
            });
  const std::size_t cap = std::max<std::size_t>(1, config.max_states_per_step);
  if (states.size() > cap) states.resize(cap);
  return states;
}

double TransitionCost(const std::vector<SolverNote>& prev_group,
                      const ChordState& prev_state, double prev_eff_anchor,
                      bool prev_has_anchor,
                      const std::vector<SolverNote>& curr_group,
                      const ChordState& curr_state,
                      const TabSolverConfig& config) {
  double cost = 0.0;
  if (prev_has_anchor && curr_state.has_fretted) {
    cost += config.shift_weight *
            std::abs(curr_state.anchor_fret - prev_eff_anchor);
  }

  const double str_diff =
      std::abs(curr_state.mean_string_idx - prev_state.mean_string_idx);
  if (str_diff > 1.0) {
    cost += config.string_skip_weight * (str_diff - 1.0);
  }

  // Penalize reusing a string that still rings from the previous step, unless
  // this note is a tie continuation on the same pitch.
  for (std::size_t c = 0; c < curr_state.pos.size(); ++c) {
    const std::size_t c_idx = curr_state.orig_indices[c];
    if (c_idx >= curr_group.size()) continue;
    for (std::size_t p = 0; p < prev_state.pos.size(); ++p) {
      const std::size_t p_idx = prev_state.orig_indices[p];
      if (p_idx >= prev_group.size()) continue;
      if (prev_state.pos[p].string_idx != curr_state.pos[c].string_idx)
        continue;
      const int prev_end =
          prev_group[p_idx].start_tick + prev_group[p_idx].duration_ticks;
      if (prev_end > curr_group[c_idx].start_tick &&
          !(prev_group[p_idx].tie_start && curr_group[c_idx].tie_stop &&
            prev_group[p_idx].midi_pitch == curr_group[c_idx].midi_pitch)) {
        cost += 2.5;
      }
    }
  }

  // Keep tied continuations across barlines on the same string and fret.
  for (std::size_t c = 0; c < curr_state.pos.size(); ++c) {
    const std::size_t c_idx = curr_state.orig_indices[c];
    if (c_idx >= curr_group.size() || !curr_group[c_idx].tie_stop) continue;
    for (std::size_t p = 0; p < prev_state.pos.size(); ++p) {
      const std::size_t p_idx = prev_state.orig_indices[p];
      if (p_idx >= prev_group.size() || !prev_group[p_idx].tie_start) continue;
      if (prev_group[p_idx].midi_pitch != curr_group[c_idx].midi_pitch)
        continue;
      if (prev_group[p_idx].start_tick + prev_group[p_idx].duration_ticks !=
          curr_group[c_idx].start_tick) {
        continue;
      }
      if (prev_state.pos[p].string_idx != curr_state.pos[c].string_idx ||
          prev_state.pos[p].fret != curr_state.pos[c].fret) {
        cost += kTieBreakPenalty;
      }
      break;
    }
  }
  return cost;
}

}  // namespace

Tuning GuitarStandardTuning() {
  return {"Guitar Standard", {64, 59, 55, 50, 45, 40}, 24};
}

Tuning GuitarDropDTuning() {
  return {"Guitar Drop D", {64, 59, 55, 50, 45, 38}, 24};
}

Tuning BassStandardTuning() {
  return {"Bass Standard", {43, 38, 33, 28}, 24};
}

Tuning UkuleleStandardTuning() {
  return {"Ukulele Standard", {69, 64, 60, 67}, 24};
}

std::vector<overtone::core::TabNote> SolveTablature(const QuantizedScore& score,
                                               const Tuning& tuning,
                                               const TabSolverConfig& config) {
  if (tuning.open_midi.empty() || tuning.max_fret < 0) return {};

  std::vector<SolverNote> all_notes;
  for (const auto& measure : score.measures) {
    for (const auto& qn : measure.notes) {
      all_notes.push_back(SolverNote{qn.midi_pitch, qn.start_tick,
                                     qn.duration_ticks, qn.velocity,
                                     qn.tie_start, qn.tie_stop});
    }
  }
  if (all_notes.empty()) return {};

  std::sort(all_notes.begin(), all_notes.end(),
            [](const SolverNote& a, const SolverNote& b) {
              if (a.start_tick != b.start_tick)
                return a.start_tick < b.start_tick;
              return a.midi_pitch < b.midi_pitch;
            });

  const std::size_t num_strings = tuning.open_midi.size();
  const int min_midi =
      *std::min_element(tuning.open_midi.begin(), tuning.open_midi.end());
  const int max_midi =
      *std::max_element(tuning.open_midi.begin(), tuning.open_midi.end()) +
      tuning.max_fret;

  // Group simultaneous notes by onset tick; cap chords exceeding string count.
  std::vector<std::vector<SolverNote>> groups;
  for (std::size_t i = 0; i < all_notes.size();) {
    const int tick = all_notes[i].start_tick;
    std::vector<SolverNote> group;
    while (i < all_notes.size() && all_notes[i].start_tick == tick) {
      if (group.empty() || group.back().midi_pitch != all_notes[i].midi_pitch) {
        group.push_back(all_notes[i]);
      }
      ++i;
    }
    if (group.size() > num_strings) {
      std::vector<SolverNote> trimmed;
      if (num_strings == 1) {
        trimmed.push_back(group.back());
      } else {
        // Retain bass root and highest voices when a chord exceeds string
        // count.
        trimmed.push_back(group.front());
        const std::size_t tail = num_strings - 1;
        for (std::size_t k = group.size() - tail; k < group.size(); ++k) {
          trimmed.push_back(group[k]);
        }
      }
      group = std::move(trimmed);
    }
    groups.push_back(std::move(group));
  }

  const std::size_t num_steps = groups.size();
  std::vector<std::vector<ChordState>> states(num_steps);
  std::vector<std::vector<double>> dp(num_steps);
  std::vector<std::vector<int>> back(num_steps);
  std::vector<std::vector<double>> eff_anchor(num_steps);
  std::vector<std::vector<bool>> has_anchor(num_steps);

  for (std::size_t t = 0; t < num_steps; ++t) {
    states[t] =
        GenerateChordStates(groups[t], tuning, config, min_midi, max_midi);
    const std::size_t m = states[t].size();
    dp[t].assign(m, std::numeric_limits<double>::infinity());
    back[t].assign(m, -1);
    eff_anchor[t].assign(m, 0.0);
    has_anchor[t].assign(m, false);

    if (t == 0 || states[t - 1].empty()) {
      for (std::size_t j = 0; j < m; ++j) {
        dp[t][j] = states[t][j].unary_cost;
        eff_anchor[t][j] = states[t][j].anchor_fret;
        has_anchor[t][j] = states[t][j].has_fretted;
      }
      continue;
    }

    for (std::size_t j = 0; j < m; ++j) {
      double best_cost = std::numeric_limits<double>::infinity();
      int best_i = 0;
      for (std::size_t i = 0; i < states[t - 1].size(); ++i) {
        const double cand =
            dp[t - 1][i] + TransitionCost(groups[t - 1], states[t - 1][i],
                                          eff_anchor[t - 1][i],
                                          has_anchor[t - 1][i], groups[t],
                                          states[t][j], config);
        if (cand < best_cost) {
          best_cost = cand;
          best_i = static_cast<int>(i);
        }
      }
      dp[t][j] = best_cost + states[t][j].unary_cost;
      back[t][j] = best_i;
      if (states[t][j].has_fretted) {
        eff_anchor[t][j] = states[t][j].anchor_fret;
        has_anchor[t][j] = true;
      } else {
        eff_anchor[t][j] = eff_anchor[t - 1][static_cast<std::size_t>(best_i)];
        has_anchor[t][j] = has_anchor[t - 1][static_cast<std::size_t>(best_i)];
      }
    }
  }

  std::vector<int> chosen(num_steps, -1);
  if (!dp.back().empty()) {
    const auto it = std::min_element(dp.back().begin(), dp.back().end());
    int cur = static_cast<int>(std::distance(dp.back().begin(), it));
    for (std::size_t t = num_steps; t-- > 0;) {
      chosen[t] = cur;
      if (t > 0 && cur >= 0) {
        cur = back[t][static_cast<std::size_t>(cur)];
      }
    }
  }

  std::vector<overtone::core::TabNote> result;
  for (std::size_t t = 0; t < num_steps; ++t) {
    const int state_idx = chosen[t];
    if (state_idx < 0 ||
        static_cast<std::size_t>(state_idx) >= states[t].size()) {
      continue;
    }
    const auto& state = states[t][static_cast<std::size_t>(state_idx)];
    for (std::size_t k = 0; k < state.pos.size(); ++k) {
      const auto& sf = state.pos[k];
      const std::size_t orig_idx =
          (k < state.orig_indices.size()) ? state.orig_indices[k] : k;
      if (orig_idx >= groups[t].size()) continue;
      const auto& sn = groups[t][orig_idx];
      overtone::core::TabNote tn;
      tn.string_number = sf.string_idx + 1;
      tn.fret = sf.fret;
      tn.midi_pitch = sf.midi_pitch;
      tn.tick = sn.start_tick;
      tn.duration_ticks = sn.duration_ticks;
      tn.velocity = sn.velocity;
      result.push_back(tn);
    }
  }

  return result;
}

}  // namespace overtone::notation

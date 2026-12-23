#include "overtone/notation/musicxml_writer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace overtone::notation {
namespace {

struct SpelledPitch {
  char step = 'C';
  int alter = 0;
  int octave = 4;
};

struct DurationSpec {
  int ticks = 1;
  const char* type = "16th";
  bool dotted = false;
  bool triplet = false;
};

std::string EscapeXml(const std::string& input) {
  std::string out;
  out.reserve(input.size());
  for (char c : input) {
    const auto u = static_cast<unsigned char>(c);
    if ((u < 0x20u && u != 0x09u && u != 0x0Au && u != 0x0Du)) continue;
    switch (c) {
      case '&':
        out += "&amp;";
        break;
      case '<':
        out += "&lt;";
        break;
      case '>':
        out += "&gt;";
        break;
      case '"':
        out += "&quot;";
        break;
      case '\'':
        out += "&apos;";
        break;
      default:
        out.push_back(c);
        break;
    }
  }
  return out;
}

SpelledPitch SpellMidiPitch(int midi_pitch, bool use_flats) {
  static constexpr std::array<char, 12> kSharpSteps = {
      'C', 'C', 'D', 'D', 'E', 'F', 'F', 'G', 'G', 'A', 'A', 'B'};
  static constexpr std::array<int, 12> kSharpAlters = {
      0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0};
  static constexpr std::array<char, 12> kFlatSteps = {
      'C', 'D', 'D', 'E', 'E', 'F', 'G', 'G', 'A', 'A', 'B', 'B'};
  static constexpr std::array<int, 12> kFlatAlters = {
      0, -1, 0, -1, 0, 0, -1, 0, -1, 0, -1, 0};

  const int pc = overtone::core::MidiToPitchClass(midi_pitch);
  SpelledPitch sp;
  sp.step = use_flats ? kFlatSteps[static_cast<std::size_t>(pc)]
                      : kSharpSteps[static_cast<std::size_t>(pc)];
  sp.alter = use_flats ? kFlatAlters[static_cast<std::size_t>(pc)]
                       : kSharpAlters[static_cast<std::size_t>(pc)];
  sp.octave = overtone::core::MidiToOctave(midi_pitch);
  return sp;
}

std::vector<DurationSpec> BuildDurationTable(int divisions) {
  std::vector<DurationSpec> table;
  auto add = [&](int num, int den, const char* type, bool dotted,
                 bool triplet) {
    const int scaled = divisions * num;
    if (scaled > 0 && scaled % den == 0) {
      table.push_back(DurationSpec{scaled / den, type, dotted, triplet});
    }
  };

  add(4, 1, "whole", false, false);
  add(3, 1, "half", true, false);
  add(2, 1, "half", false, false);
  add(3, 2, "quarter", true, false);
  add(1, 1, "quarter", false, false);
  add(3, 4, "eighth", true, false);
  add(2, 3, "quarter", false, true);
  add(1, 2, "eighth", false, false);
  add(3, 8, "16th", true, false);
  add(1, 3, "eighth", false, true);
  add(1, 4, "16th", false, false);
  add(1, 6, "16th", false, true);
  add(1, 8, "32nd", false, false);

  std::sort(table.begin(), table.end(),
            [](const DurationSpec& a, const DurationSpec& b) {
              if (a.ticks != b.ticks) return a.ticks > b.ticks;
              if (a.triplet != b.triplet) return !a.triplet;
              return !a.dotted;
            });
  table.erase(std::unique(table.begin(), table.end(),
                          [](const DurationSpec& a, const DurationSpec& b) {
                            return a.ticks == b.ticks;
                          }),
              table.end());
  return table;
}

std::vector<DurationSpec> DecomposeDuration(
    int ticks, const std::vector<DurationSpec>& table) {
  std::vector<DurationSpec> parts;
  int rem = ticks;
  while (rem > 0) {
    bool matched = false;
    for (const auto& spec : table) {
      if (spec.ticks <= rem) {
        parts.push_back(spec);
        rem -= spec.ticks;
        matched = true;
        break;
      }
    }
    if (!matched) {
      parts.push_back(DurationSpec{rem, "16th", false, false});
      break;
    }
  }
  return parts;
}

void EmitDurationMetadata(std::ostringstream& out, const DurationSpec& ds) {
  out << "        <duration>" << ds.ticks << "</duration>\n";
}

void EmitTypeMetadata(std::ostringstream& out, const DurationSpec& ds) {
  out << "        <type>" << ds.type << "</type>\n";
  if (ds.dotted) {
    out << "        <dot/>\n";
  }
  if (ds.triplet) {
    out << "        <time-modification>\n"
        << "          <actual-notes>3</actual-notes>\n"
        << "          <normal-notes>2</normal-notes>\n"
        << "        </time-modification>\n";
  }
}

void EmitRests(std::ostringstream& out, int gap_ticks,
               const std::vector<DurationSpec>& dur_table) {
  for (const auto& ds : DecomposeDuration(gap_ticks, dur_table)) {
    out << "      <note>\n"
        << "        <rest/>\n";
    EmitDurationMetadata(out, ds);
    out << "        <voice>1</voice>\n";
    EmitTypeMetadata(out, ds);
    out << "      </note>\n";
  }
}

struct MeasureChord {
  int local_tick = 0;
  const ChordEvent* event = nullptr;
};

const char* ChordQualityToMusicXmlKind(ChordQuality quality) {
  switch (quality) {
    case ChordQuality::kMajor:
      return "major";
    case ChordQuality::kMinor:
      return "minor";
    case ChordQuality::kDim:
      return "diminished";
    case ChordQuality::kAug:
      return "augmented";
    case ChordQuality::kSus2:
      return "suspended-second";
    case ChordQuality::kSus4:
      return "suspended-fourth";
    case ChordQuality::kMaj7:
      return "major-seventh";
    case ChordQuality::kDom7:
      return "dominant";
    case ChordQuality::kMin7:
      return "minor-seventh";
    case ChordQuality::kHalfDim7:
      return "half-diminished";
    case ChordQuality::kDim7:
      return "diminished-seventh";
    case ChordQuality::kPower5:
      return "power";
    case ChordQuality::kNone:
      return "none";
  }
  return "none";
}

void EmitHarmony(std::ostringstream& out, const ChordEvent& chord,
                 bool use_flats) {
  if (chord.quality == ChordQuality::kNone || chord.root_pitch_class < 0) {
    return;
  }
  const SpelledPitch root = SpellMidiPitch(chord.root_pitch_class, use_flats);
  const int root_pc = overtone::core::MidiToPitchClass(chord.root_pitch_class);
  out << "      <harmony>\n"
      << "        <root>\n"
      << "          <root-step>" << root.step << "</root-step>\n";
  if (root.alter != 0) {
    out << "          <root-alter>" << root.alter << "</root-alter>\n";
  }
  out << "        </root>\n"
      << "        <kind>"
      << EscapeXml(ChordQualityToMusicXmlKind(chord.quality)) << "</kind>\n";
  if (chord.bass_pitch_class >= 0) {
    const int bass_pc =
        overtone::core::MidiToPitchClass(chord.bass_pitch_class);
    if (bass_pc != root_pc) {
      const SpelledPitch bass = SpellMidiPitch(bass_pc, use_flats);
      out << "        <bass>\n"
          << "          <bass-step>" << bass.step << "</bass-step>\n";
      if (bass.alter != 0) {
        out << "          <bass-alter>" << bass.alter << "</bass-alter>\n";
      }
      out << "        </bass>\n";
    }
  }
  out << "      </harmony>\n";
}

void EmitRestsWithChords(std::ostringstream& out, int start_local,
                         int end_local,
                         const std::vector<DurationSpec>& dur_table,
                         const std::vector<MeasureChord>& measure_chords,
                         std::size_t& chord_idx, bool use_flats) {
  int pos = start_local;
  while (chord_idx < measure_chords.size() &&
         measure_chords[chord_idx].local_tick < end_local) {
    const int c_tick = std::max(pos, measure_chords[chord_idx].local_tick);
    if (c_tick > pos) {
      EmitRests(out, c_tick - pos, dur_table);
      pos = c_tick;
    }
    EmitHarmony(out, *measure_chords[chord_idx].event, use_flats);
    ++chord_idx;
  }
  if (end_local > pos) {
    EmitRests(out, end_local - pos, dur_table);
  }
}

std::string FormatTempo(double bpm) {
  const double safe = (std::isfinite(bpm) && bpm > 0.0) ? bpm : 120.0;
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2) << safe;
  std::string s = oss.str();
  while (s.find('.') != std::string::npos && s.back() == '0') s.pop_back();
  if (!s.empty() && s.back() == '.') s.pop_back();
  return s;
}

using TabLookupKey = std::pair<int, int>;  // (tick, midi_pitch)

void EmitNoteSegments(std::ostringstream& out, const QuantizedNote& qn,
                      int voice, bool is_chord, bool use_flats,
                      bool include_tab,
                      const overtone::core::TabNote* tab_match,
                      const std::vector<DurationSpec>& dur_table) {
  const auto parts = DecomposeDuration(qn.duration_ticks, dur_table);
  const SpelledPitch sp = SpellMidiPitch(qn.midi_pitch, use_flats);

  for (std::size_t idx = 0; idx < parts.size(); ++idx) {
    const auto& ds = parts[idx];
    const bool seg_tie_stop = qn.tie_stop || (idx > 0);
    const bool seg_tie_start = qn.tie_start || (idx + 1 < parts.size());

    out << "      <note>\n";
    if (is_chord) {
      out << "        <chord/>\n";
    }
    out << "        <pitch>\n"
        << "          <step>" << sp.step << "</step>\n";
    if (sp.alter != 0) {
      out << "          <alter>" << sp.alter << "</alter>\n";
    }
    out << "          <octave>" << sp.octave << "</octave>\n"
        << "        </pitch>\n";
    EmitDurationMetadata(out, ds);
    if (seg_tie_stop) {
      out << "        <tie type=\"stop\"/>\n";
    }
    if (seg_tie_start) {
      out << "        <tie type=\"start\"/>\n";
    }
    out << "        <voice>" << voice << "</voice>\n";
    EmitTypeMetadata(out, ds);

    const bool has_tab = include_tab && tab_match != nullptr && idx == 0;
    const bool has_tuplet = ds.triplet;
    if (seg_tie_stop || seg_tie_start || has_tab || has_tuplet) {
      out << "        <notations>\n";
      if (seg_tie_stop) {
        out << "          <tied type=\"stop\"/>\n";
      }
      if (seg_tie_start) {
        out << "          <tied type=\"start\"/>\n";
      }
      if (has_tuplet) {
        out << "          <tuplet type=\"start\" bracket=\"yes\"/>\n";
      }
      if (has_tab) {
        out << "          <technical>\n"
            << "            <string>" << tab_match->string_number
            << "</string>\n"
            << "            <fret>" << tab_match->fret << "</fret>\n"
            << "          </technical>\n";
      }
      out << "        </notations>\n";
    }
    out << "      </note>\n";
  }
}

void EmitAttributes(std::ostringstream& out, const QuantizedScore& score,
                    const MusicXmlOptions& options, bool use_flats) {
  const int beats = std::max(1, score.time_signature.numerator);
  const int beat_type = std::max(1, score.time_signature.denominator);
  const int divisions = std::max(1, score.divisions);

  bool use_bass_clef = false;
  if (!options.tuning.open_midi.empty()) {
    const double avg_midi =
        std::accumulate(options.tuning.open_midi.begin(),
                        options.tuning.open_midi.end(), 0.0) /
        static_cast<double>(options.tuning.open_midi.size());
    use_bass_clef = (avg_midi < 50.0);
  }

  out << "      <attributes>\n"
      << "        <divisions>" << divisions << "</divisions>\n"
      << "        <key>\n"
      << "          <fifths>" << score.key.fifths << "</fifths>\n"
      << "          <mode>" << (score.key.is_minor ? "minor" : "major")
      << "</mode>\n"
      << "        </key>\n"
      << "        <time>\n"
      << "          <beats>" << beats << "</beats>\n"
      << "          <beat-type>" << beat_type << "</beat-type>\n"
      << "        </time>\n"
      << "        <clef>\n"
      << "          <sign>" << (use_bass_clef ? "F" : "G") << "</sign>\n"
      << "          <line>" << (use_bass_clef ? 4 : 2) << "</line>\n"
      << (use_bass_clef || options.tuning.open_midi.empty()
              ? ""
              : "          <clef-octave-change>-1</clef-octave-change>\n")
      << "        </clef>\n";

  if (options.include_tab && !options.tuning.open_midi.empty()) {
    const int num_strings = static_cast<int>(options.tuning.open_midi.size());
    out << "        <staff-details lines=\"" << num_strings << "\">\n"
        << "          <staff-lines>" << num_strings << "</staff-lines>\n";
    // MusicXML <staff-tuning line="1"> corresponds to the lowest-pitched
    // string.
    for (int line = 1; line <= num_strings; ++line) {
      const int midi =
          options.tuning
              .open_midi[static_cast<std::size_t>(num_strings - line)];
      const SpelledPitch sp = SpellMidiPitch(midi, use_flats);
      out << "          <staff-tuning line=\"" << line << "\">\n"
          << "            <tuning-step>" << sp.step << "</tuning-step>\n";
      if (sp.alter != 0) {
        out << "            <tuning-alter>" << sp.alter << "</tuning-alter>\n";
      }
      out << "            <tuning-octave>" << sp.octave << "</tuning-octave>\n"
          << "          </staff-tuning>\n";
    }
    out << "        </staff-details>\n";
  }

  out << "      </attributes>\n";
}

}  // namespace

std::string RenderMusicXml(
    const QuantizedScore& score,
    const std::vector<overtone::core::TabNote>& tab_notes,
    const MusicXmlOptions& options) {
  const int divisions = std::max(1, score.divisions);
  const int beats = std::max(1, score.time_signature.numerator);
  const int beat_type = std::max(1, score.time_signature.denominator);
  const int ticks_per_measure = std::max(
      1, static_cast<int>(std::llround(static_cast<double>(beats) * 4.0 *
                                       static_cast<double>(divisions) /
                                       static_cast<double>(beat_type))));
  const bool use_flats = (score.key.fifths < 0);
  const auto dur_table = BuildDurationTable(divisions);
  const std::string tempo_str = FormatTempo(score.bpm);

  std::map<TabLookupKey, std::vector<const overtone::core::TabNote*>> tab_map;
  for (const auto& tn : tab_notes) {
    tab_map[{tn.tick, tn.midi_pitch}].push_back(&tn);
  }
  std::map<TabLookupKey, std::size_t> tab_cursor;

  auto find_tab =
      [&](const QuantizedNote& qn) -> const overtone::core::TabNote* {
    const TabLookupKey key{qn.start_tick, qn.midi_pitch};
    const auto it = tab_map.find(key);
    if (it != tab_map.end() && !it->second.empty()) {
      std::size_t& idx = tab_cursor[key];
      if (idx < it->second.size()) return it->second[idx++];
      return it->second.back();
    }
    // Fall back to octave-folded entries produced when pitches lie outside
    // tuning.
    for (int shift : {12, -12, 24, -24}) {
      const TabLookupKey folded{qn.start_tick, qn.midi_pitch + shift};
      const auto fit = tab_map.find(folded);
      if (fit != tab_map.end() && !fit->second.empty()) {
        std::size_t& idx = tab_cursor[folded];
        if (idx < fit->second.size()) return fit->second[idx++];
        return fit->second.back();
      }
    }
    return nullptr;
  };

  std::ostringstream out;
  out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
      << "<!DOCTYPE score-partwise PUBLIC \"-//Recordare//DTD MusicXML 4.0 "
         "Partwise//EN\" \"http://www.musicxml.org/dtds/partwise.dtd\">\n"
      << "<score-partwise version=\"4.0\">\n"
      << "  <work>\n"
      << "    <work-title>" << EscapeXml(options.title) << "</work-title>\n"
      << "  </work>\n"
      << "  <identification>\n"
      << "    <encoding>\n"
      << "      <software>Overtone</software>\n"
      << "    </encoding>\n"
      << "  </identification>\n"
      << "  <part-list>\n"
      << "    <score-part id=\"P1\">\n"
      << "      <part-name>" << EscapeXml(options.part_name) << "</part-name>\n"
      << "    </score-part>\n"
      << "  </part-list>\n"
      << "  <part id=\"P1\">\n";

  const bool emit_chords = options.include_chords && !options.chords.empty();
  const double safe_bpm =
      (std::isfinite(score.bpm) && score.bpm > 0.0) ? score.bpm : 120.0;
  const double beat_dur_sec = 60.0 / safe_bpm;
  std::vector<double> sorted_beats;
  sorted_beats.reserve(options.beats_sec.size());
  for (double t : options.beats_sec) {
    if (std::isfinite(t)) sorted_beats.push_back(t);
  }
  std::sort(sorted_beats.begin(), sorted_beats.end());
  auto sec_to_beat = [&](double time_sec) -> double {
    if (sorted_beats.empty()) return time_sec / beat_dur_sec;
    if (sorted_beats.size() == 1 || time_sec <= sorted_beats.front()) {
      return (time_sec - sorted_beats.front()) / beat_dur_sec;
    }
    if (time_sec >= sorted_beats.back()) {
      return static_cast<double>(sorted_beats.size() - 1) +
             (time_sec - sorted_beats.back()) / beat_dur_sec;
    }
    const auto it =
        std::upper_bound(sorted_beats.begin(), sorted_beats.end(), time_sec);
    const std::size_t idx =
        static_cast<std::size_t>(std::distance(sorted_beats.begin(), it) - 1);
    const double seg = sorted_beats[idx + 1] - sorted_beats[idx];
    if (seg <= 1e-9) return static_cast<double>(idx);
    return static_cast<double>(idx) + (time_sec - sorted_beats[idx]) / seg;
  };
  std::map<int, std::vector<MeasureChord>> chords_by_measure;
  if (emit_chords) {
    for (const auto& ch : options.chords) {
      if (ch.quality == ChordQuality::kNone || ch.root_pitch_class < 0 ||
          !std::isfinite(ch.start_sec)) {
        continue;
      }
      const double beat = sec_to_beat(ch.start_sec);
      const int tick = std::max(
          0,
          static_cast<int>(
              std::llround(beat * static_cast<double>(divisions))));
      const int m_num = tick / ticks_per_measure + 1;
      const int local = tick % ticks_per_measure;
      chords_by_measure[m_num].push_back(MeasureChord{local, &ch});
    }
    for (auto& [m_num, list] : chords_by_measure) {
      (void)m_num;
      std::stable_sort(list.begin(), list.end(),
                       [](const MeasureChord& a, const MeasureChord& b) {
                         return a.local_tick < b.local_tick;
                       });
      std::vector<MeasureChord> dedup;
      for (const auto& item : list) {
        if (!dedup.empty() && dedup.back().local_tick == item.local_tick) {
          dedup.back() = item;
        } else {
          dedup.push_back(item);
        }
      }
      list = std::move(dedup);
    }
  }

  const std::size_t num_measures =
      score.measures.empty() ? 1 : score.measures.size();

  for (std::size_t m_idx = 0; m_idx < num_measures; ++m_idx) {
    const int measure_num = score.measures.empty()
                                ? 1
                                : score.measures[m_idx].number;
    const int measure_start = (measure_num - 1) * ticks_per_measure;

    out << "    <measure number=\"" << measure_num << "\">\n";
    if (m_idx == 0) {
      EmitAttributes(out, score, options, use_flats);

      out << "      <direction placement=\"above\">\n"
          << "        <direction-type>\n"
          << "          <metronome>\n"
          << "            <beat-unit>"
          << ((beat_type == 8 && beats % 3 == 0 && beats >= 6) ? "eighth"
                                                               : "quarter")
          << "</beat-unit>\n"
          << "            <per-minute>" << tempo_str << "</per-minute>\n"
          << "          </metronome>\n"
          << "        </direction-type>\n"
          << "        <sound tempo=\"" << tempo_str << "\"/>\n"
          << "      </direction>\n";
    }

    const std::vector<MeasureChord>* m_chords_ptr = nullptr;
    if (emit_chords) {
      const auto it = chords_by_measure.find(measure_num);
      if (it != chords_by_measure.end()) {
        m_chords_ptr = &it->second;
      }
    }
    const std::vector<MeasureChord> empty_chords;
    const auto& m_chords = m_chords_ptr ? *m_chords_ptr : empty_chords;
    std::size_t chord_idx = 0;

    if (score.measures.empty() || score.measures[m_idx].notes.empty()) {
      if (emit_chords && !m_chords.empty()) {
        EmitRestsWithChords(out, 0, ticks_per_measure, dur_table, m_chords,
                            chord_idx, use_flats);
      } else {
        EmitRests(out, ticks_per_measure, dur_table);
      }
      out << "    </measure>\n";
      continue;
    }

    std::vector<QuantizedNote> notes = score.measures[m_idx].notes;
    std::sort(notes.begin(), notes.end(),
              [](const QuantizedNote& a, const QuantizedNote& b) {
                if (a.start_tick != b.start_tick) {
                  return a.start_tick < b.start_tick;
                }
                if (a.is_chord != b.is_chord) return !a.is_chord;
                return a.midi_pitch < b.midi_pitch;
              });

    int cursor = 0;
    for (std::size_t i = 0; i < notes.size();) {
      const int onset_tick = notes[i].start_tick;
      const int local_start =
          std::clamp(onset_tick - measure_start, 0, ticks_per_measure);

      std::vector<QuantizedNote> group;
      while (i < notes.size() && notes[i].start_tick == onset_tick) {
        group.push_back(notes[i]);
        ++i;
      }

      if (local_start > cursor) {
        if (emit_chords && !m_chords.empty()) {
          EmitRestsWithChords(out, cursor, local_start, dur_table, m_chords,
                              chord_idx, use_flats);
        } else {
          EmitRests(out, local_start - cursor, dur_table);
        }
        cursor = local_start;
      } else if (local_start < cursor) {
        out << "      <backup>\n"
            << "        <duration>" << (cursor - local_start) << "</duration>\n"
            << "      </backup>\n";
        cursor = local_start;
      }

      while (chord_idx < m_chords.size() &&
             m_chords[chord_idx].local_tick <= local_start) {
        EmitHarmony(out, *m_chords[chord_idx].event, use_flats);
        ++chord_idx;
      }

      const int primary_dur = std::clamp(group[0].duration_ticks, 1,
                                         ticks_per_measure - local_start);
      QuantizedNote primary = group[0];
      primary.duration_ticks = primary_dur;
      EmitNoteSegments(out, primary, 1, false, use_flats, options.include_tab,
                       find_tab(group[0]), dur_table);
      cursor = local_start + primary_dur;

      int alt_voice = 2;
      for (std::size_t k = 1; k < group.size(); ++k) {
        QuantizedNote note_k = group[k];
        note_k.duration_ticks = std::clamp(note_k.duration_ticks, 1,
                                           ticks_per_measure - local_start);
        if (note_k.duration_ticks == primary_dur) {
          EmitNoteSegments(out, note_k, 1, true, use_flats, options.include_tab,
                           find_tab(group[k]), dur_table);
        } else {
          out << "      <backup>\n"
              << "        <duration>" << (cursor - local_start)
              << "</duration>\n"
              << "      </backup>\n";
          EmitNoteSegments(out, note_k, alt_voice++, false, use_flats,
                           options.include_tab, find_tab(group[k]), dur_table);
          const int alt_end = local_start + note_k.duration_ticks;
          if (alt_end < cursor) {
            out << "      <forward>\n"
                << "        <duration>" << (cursor - alt_end)
                << "</duration>\n"
                << "      </forward>\n";
          } else if (alt_end > cursor) {
            cursor = alt_end;
          }
        }
      }

      if (emit_chords && chord_idx < m_chords.size() &&
          m_chords[chord_idx].local_tick < cursor) {
        // Place mid-note harmonies using backup/forward so note durations stay
        // intact.
        const int next_onset =
            (i < notes.size())
                ? std::clamp(notes[i].start_tick - measure_start, 0,
                             ticks_per_measure)
                : ticks_per_measure;
        const int span_limit = std::min(cursor, next_onset);
        const int saved_cursor = cursor;
        int h_pos = saved_cursor;
        bool moved = false;
        while (chord_idx < m_chords.size() &&
               m_chords[chord_idx].local_tick < span_limit) {
          const int c_tick = m_chords[chord_idx].local_tick;
          if (c_tick < h_pos) {
            out << "      <backup>\n"
                << "        <duration>" << (h_pos - c_tick) << "</duration>\n"
                << "      </backup>\n";
            h_pos = c_tick;
            moved = true;
          } else if (c_tick > h_pos) {
            out << "      <forward>\n"
                << "        <duration>" << (c_tick - h_pos) << "</duration>\n"
                << "      </forward>\n";
            h_pos = c_tick;
            moved = true;
          }
          EmitHarmony(out, *m_chords[chord_idx].event, use_flats);
          ++chord_idx;
        }
        if (moved && h_pos < saved_cursor) {
          out << "      <forward>\n"
              << "        <duration>" << (saved_cursor - h_pos)
              << "</duration>\n"
              << "      </forward>\n";
        }
      }
    }

    if (cursor < ticks_per_measure) {
      if (emit_chords && !m_chords.empty()) {
        EmitRestsWithChords(out, cursor, ticks_per_measure, dur_table, m_chords,
                            chord_idx, use_flats);
      } else {
        EmitRests(out, ticks_per_measure - cursor, dur_table);
      }
    }

    out << "    </measure>\n";
  }

  out << "  </part>\n"
      << "</score-partwise>\n";
  return out.str();
}

bool WriteMusicXml(const std::string& path, const QuantizedScore& score,
                   const std::vector<overtone::core::TabNote>& tab_notes,
                   const MusicXmlOptions& options) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  if (!file.is_open()) return false;
  const std::string xml = RenderMusicXml(score, tab_notes, options);
  file.write(xml.data(), static_cast<std::streamsize>(xml.size()));
  return file.good();
}

}  // namespace overtone::notation

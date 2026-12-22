#include "overtone/core/synth.h"
#include "overtone/core/types.h"
#include "overtone/notation/ascii_tab.h"
#include "overtone/notation/beat_tracker.h"
#include "overtone/notation/key_estimator.h"
#include "overtone/notation/musicxml_writer.h"
#include "overtone/notation/quantizer.h"
#include "overtone/notation/tab_solver.h"
#include "overtone/test/check.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

overtone::core::AudioBuffer MakeDrumTrack(double bpm, double duration_sec,
                                     int sample_rate = 44100) {
  overtone::core::AudioBuffer buf;
  buf.sample_rate = sample_rate;
  buf.channels = 1;
  buf.samples.assign(
      static_cast<std::size_t>(std::ceil(duration_sec * sample_rate)), 0.0f);

  const double beat_sec = 60.0 / bpm;
  int beat = 0;
  for (double t = 0.0; t < duration_sec - 0.05; t += beat_sec, ++beat) {
    if (beat % 4 == 0) {
      overtone::core::AddDrumHit(buf, t, "kick", 0.9f);
    } else if (beat % 2 == 1) {
      overtone::core::AddDrumHit(buf, t, "snare", 0.75f);
    } else {
      overtone::core::AddDrumHit(buf, t, "kick", 0.7f);
    }
    overtone::core::AddDrumHit(buf, t, "hihat", 0.35f);
  }
  return buf;
}

std::vector<overtone::core::NoteEvent> MakeScaleNotes(
    const std::vector<int>& pitches, double step_sec = 0.5,
    float velocity = 0.8f) {
  std::vector<overtone::core::NoteEvent> notes;
  for (std::size_t i = 0; i < pitches.size(); ++i) {
    overtone::core::NoteEvent n;
    n.start_sec = static_cast<double>(i) * step_sec;
    n.end_sec = n.start_sec + step_sec;
    n.midi_pitch = pitches[i];
    n.velocity = velocity;
    notes.push_back(n);
  }
  return notes;
}

// Verifies basic XML well-formedness: balanced open/close tags, quoted
// attributes, and properly escaped entity references in text nodes.
bool IsWellFormedXml(const std::string& xml) {
  std::vector<std::string> stack;
  std::size_t i = 0;
  while (i < xml.size()) {
    if (xml[i] == '<') {
      if (i + 1 >= xml.size()) return false;
      if (xml.compare(i, 2, "<?") == 0) {
        const auto end = xml.find("?>", i + 2);
        if (end == std::string::npos) return false;
        i = end + 2;
        continue;
      }
      if (xml.compare(i, 2, "<!") == 0) {
        const auto end = xml.find('>', i + 2);
        if (end == std::string::npos) return false;
        i = end + 1;
        continue;
      }
      const bool closing = (xml[i + 1] == '/');
      std::size_t pos = closing ? i + 2 : i + 1;
      const std::size_t name_start = pos;
      while (pos < xml.size() && xml[pos] != ' ' && xml[pos] != '\t' &&
             xml[pos] != '\n' && xml[pos] != '\r' && xml[pos] != '/' &&
             xml[pos] != '>') {
        ++pos;
      }
      const std::string name = xml.substr(name_start, pos - name_start);
      if (name.empty()) return false;

      bool self_closing = false;
      bool in_quote = false;
      char quote_ch = '\0';
      while (pos < xml.size()) {
        const char ch = xml[pos];
        if (in_quote) {
          if (ch == quote_ch) in_quote = false;
        } else {
          if (ch == '"' || ch == '\'') {
            in_quote = true;
            quote_ch = ch;
          } else if (ch == '>') {
            break;
          } else if (ch == '/' && pos + 1 < xml.size() && xml[pos + 1] == '>') {
            self_closing = true;
            ++pos;
            break;
          }
        }
        ++pos;
      }
      if (in_quote || pos >= xml.size()) return false;
      if (closing) {
        if (stack.empty() || stack.back() != name) return false;
        stack.pop_back();
      } else if (!self_closing) {
        stack.push_back(name);
      }
      i = pos + 1;
    } else if (xml[i] == '&') {
      const auto semi = xml.find(';', i + 1);
      if (semi == std::string::npos) return false;
      const std::string ent = xml.substr(i, semi - i + 1);
      if (ent != "&amp;" && ent != "&lt;" && ent != "&gt;" &&
          ent != "&quot;" && ent != "&apos;") {
        return false;
      }
      i = semi + 1;
    } else {
      ++i;
    }
  }
  return stack.empty();
}

std::vector<std::string> SplitLines(const std::string& s) {
  std::vector<std::string> lines;
  std::istringstream iss(s);
  std::string line;
  while (std::getline(iss, line)) {
    lines.push_back(line);
  }
  return lines;
}

}  // namespace

OVT_TEST(BeatTracker120Bpm) {
  const auto drums = MakeDrumTrack(120.0, 8.0);
  const auto grid = overtone::notation::TrackBeats(drums);
  OVT_EXPECT_NEAR(grid.bpm, 120.0, 2.0);
  OVT_EXPECT_TRUE(grid.beats_sec.size() >= 12);
  OVT_EXPECT_TRUE(!grid.downbeats_sec.empty());
  OVT_EXPECT_EQ(grid.time_signature.numerator, 4);
  OVT_EXPECT_EQ(grid.time_signature.denominator, 4);
}

OVT_TEST(BeatTracker95Bpm) {
  const auto drums = MakeDrumTrack(95.0, 10.0);
  const auto grid = overtone::notation::TrackBeats(drums);
  OVT_EXPECT_NEAR(grid.bpm, 95.0, 2.5);
  OVT_EXPECT_TRUE(grid.beats_sec.size() >= 12);
  OVT_EXPECT_TRUE(!grid.downbeats_sec.empty());
}

OVT_TEST(KeyEstimatorMajorAndMinor) {
  // C major: C-D-E-F-G-A-B-C with extra weight on tonic and dominant.
  const auto c_maj = overtone::notation::EstimateKey(
      MakeScaleNotes({60, 64, 67, 60, 62, 64, 65, 67, 69, 71, 72, 67, 60}));
  OVT_EXPECT_EQ(c_maj.fifths, 0);
  OVT_EXPECT_EQ(c_maj.is_minor, false);
  OVT_EXPECT_EQ(c_maj.tonic_pitch_class, 0);
  OVT_EXPECT_TRUE(c_maj.correlation > 0.7);

  // G major: G-A-B-C-D-E-F#-G.
  const auto g_maj = overtone::notation::EstimateKey(
      MakeScaleNotes({67, 71, 74, 67, 69, 71, 72, 74, 76, 78, 79, 74, 67}));
  OVT_EXPECT_EQ(g_maj.fifths, 1);
  OVT_EXPECT_EQ(g_maj.is_minor, false);
  OVT_EXPECT_EQ(g_maj.tonic_pitch_class, 7);

  // F major: F-G-A-Bb-C-D-E-F.
  const auto f_maj = overtone::notation::EstimateKey(
      MakeScaleNotes({65, 69, 72, 65, 67, 69, 70, 72, 74, 76, 77, 72, 65}));
  OVT_EXPECT_EQ(f_maj.fifths, -1);
  OVT_EXPECT_EQ(f_maj.is_minor, false);
  OVT_EXPECT_EQ(f_maj.tonic_pitch_class, 5);

  // A minor: A-C-E tonic/dominant emphasis with leading tone G# / natural G.
  const auto a_min = overtone::notation::EstimateKey(
      MakeScaleNotes({57, 60, 64, 57, 59, 60, 62, 64, 65, 67, 64, 60, 57}));
  OVT_EXPECT_EQ(a_min.fifths, 0);
  OVT_EXPECT_EQ(a_min.is_minor, true);
  OVT_EXPECT_EQ(a_min.tonic_pitch_class, 9);

  // Audio chroma key estimation on synthesized C major triad sequence.
  const std::vector<overtone::core::SynthNoteSpec> synth_specs = {
      {0.0, 2.0, 48, 0.5f, 3},
      {0.0, 2.0, 60, 0.5f, 3},
      {0.0, 2.0, 64, 0.4f, 3},
      {0.0, 2.0, 67, 0.45f, 3},
      {2.0, 3.0, 65, 0.35f, 3},
      {2.0, 3.0, 69, 0.35f, 3},
      {3.0, 4.0, 67, 0.4f, 3},
      {3.0, 4.0, 71, 0.3f, 3},
      {4.0, 6.0, 60, 0.5f, 3},
      {4.0, 6.0, 64, 0.4f, 3},
  };
  const auto audio = overtone::core::SynthNotes(synth_specs, 44100, 6.0);
  const auto audio_key = overtone::notation::EstimateKeyFromAudio(audio);
  OVT_EXPECT_EQ(audio_key.tonic_pitch_class, 0);
  OVT_EXPECT_EQ(audio_key.is_minor, false);
  OVT_EXPECT_EQ(audio_key.fifths, 0);
}

OVT_TEST(QuantizerBarlineTieSplitAndChords) {
  overtone::core::BeatGrid grid;
  grid.bpm = 120.0;
  grid.time_signature = {4, 4};
  grid.beats_sec = {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5};

  overtone::notation::QuantizeConfig cfg;
  cfg.divisions = 4;  // 16 ticks per 4/4 measure.

  std::vector<overtone::core::NoteEvent> notes;
  // Note crossing barline from beat 3 (1.5s, tick 12) to beat 5 (2.5s, tick 20).
  notes.push_back({1.5, 2.5, 64, 0.9f, 1.0f, "guitar", {}});
  // Simultaneous chord on beat 1 (tick 0).
  notes.push_back({0.0, 0.5, 60, 0.8f, 1.0f, "guitar", {}});
  notes.push_back({0.0, 0.5, 64, 0.8f, 1.0f, "guitar", {}});
  notes.push_back({0.0, 0.5, 67, 0.8f, 1.0f, "guitar", {}});

  const auto score = overtone::notation::QuantizeNotes(notes, grid, {}, cfg);
  OVT_EXPECT_EQ(score.measures.size(), std::size_t{2});

  // Verify chord flags on measure 1 beat 1.
  int chord_count = 0;
  for (const auto& qn : score.measures[0].notes) {
    if (qn.start_tick == 0 && qn.is_chord) ++chord_count;
  }
  OVT_EXPECT_EQ(chord_count, 2);

  // Locate the two tied segments across the barline.
  const overtone::notation::QuantizedNote* first = nullptr;
  const overtone::notation::QuantizedNote* second = nullptr;
  for (const auto& qn : score.measures[0].notes) {
    if (qn.start_tick == 12 && qn.midi_pitch == 64) first = &qn;
  }
  for (const auto& qn : score.measures[1].notes) {
    if (qn.start_tick == 16 && qn.midi_pitch == 64) second = &qn;
  }
  OVT_EXPECT_TRUE(first != nullptr);
  OVT_EXPECT_TRUE(second != nullptr);
  OVT_EXPECT_TRUE(first->tie_start);
  OVT_EXPECT_TRUE(!first->tie_stop);
  OVT_EXPECT_TRUE(!second->tie_start);
  OVT_EXPECT_TRUE(second->tie_stop);
  OVT_EXPECT_EQ(first->duration_ticks + second->duration_ticks, 8);
}

OVT_TEST(TabSolverOpenChordAndScaleSpan) {
  const auto tuning = overtone::notation::GuitarStandardTuning();
  overtone::notation::QuantizedScore score;
  score.time_signature = {4, 4};
  score.divisions = 4;
  score.bpm = 120.0;

  overtone::notation::QuantizedMeasure m1;
  m1.number = 1;
  // Open C major chord: C3, E3, G3, C4, E4.
  const std::vector<int> c_chord = {48, 52, 55, 60, 64};
  for (std::size_t i = 0; i < c_chord.size(); ++i) {
    m1.notes.push_back(
        {c_chord[i], 0, 4, 0.8f, false, false, i > 0});
  }
  // Open-position C major scale run: C4, D4, E4, F4, G4.
  const std::vector<int> scale = {60, 62, 64, 65, 67};
  for (std::size_t i = 0; i < scale.size(); ++i) {
    m1.notes.push_back(
        {scale[i], static_cast<int>(4 + i * 2), 2, 0.8f, false, false, false});
  }
  score.measures.push_back(m1);

  const auto tabs = overtone::notation::SolveTablature(score, tuning);
  OVT_EXPECT_EQ(tabs.size(), c_chord.size() + scale.size());

  std::set<int> chord_strings;
  int min_fretted = std::numeric_limits<int>::max();
  int max_fretted = -1;
  for (const auto& tn : tabs) {
    OVT_EXPECT_TRUE(tn.string_number >= 1 &&
                    tn.string_number <= static_cast<int>(tuning.open_midi.size()));
    OVT_EXPECT_EQ(tuning.open_midi[static_cast<std::size_t>(tn.string_number - 1)] +
                      tn.fret,
                  tn.midi_pitch);
    if (tn.tick == 0) {
      OVT_EXPECT_TRUE(chord_strings.insert(tn.string_number).second);
    }
    if (tn.fret > 0) {
      min_fretted = std::min(min_fretted, tn.fret);
      max_fretted = std::max(max_fretted, tn.fret);
    }
  }
  OVT_EXPECT_TRUE(max_fretted >= min_fretted);
  OVT_EXPECT_TRUE((max_fretted - min_fretted) <= 4);
}

OVT_TEST(TabSolverTwelfthFretAndFolding) {
  const auto tuning = overtone::notation::GuitarStandardTuning();
  overtone::notation::QuantizedScore score;
  score.time_signature = {4, 4};
  score.divisions = 4;
  score.bpm = 120.0;

  overtone::notation::QuantizedMeasure m1;
  m1.number = 1;
  // Melodic passage around the 12th fret: E5(76)-F#5(78)-G5(79)-E5(76)-B4(71)-E5(76).
  // Playing B4 at string 2 fret 12 avoids jumping down to string 1 fret 7.
  const std::vector<int> melody = {76, 78, 79, 76, 71, 76};
  for (std::size_t i = 0; i < melody.size(); ++i) {
    m1.notes.push_back(
        {melody[i], static_cast<int>(i * 2), 2, 0.8f, false, false, false});
  }
  score.measures.push_back(m1);

  const auto tabs = overtone::notation::SolveTablature(score, tuning);
  OVT_EXPECT_EQ(tabs.size(), melody.size());
  for (const auto& tn : tabs) {
    OVT_EXPECT_EQ(tuning.open_midi[static_cast<std::size_t>(tn.string_number - 1)] +
                      tn.fret,
                  tn.midi_pitch);
  }
  // Confirm B4 (index 4) stayed near the 12th fret rather than jumping to fret 7.
  OVT_EXPECT_EQ(tabs[4].midi_pitch, 71);
  OVT_EXPECT_EQ(tabs[4].string_number, 2);
  OVT_EXPECT_EQ(tabs[4].fret, 12);

  // Verify out-of-range pitch folding preserves pitch class and tuning invariant.
  overtone::notation::QuantizedScore oor_score;
  oor_score.time_signature = {4, 4};
  oor_score.divisions = 4;
  overtone::notation::QuantizedMeasure om;
  om.number = 1;
  om.notes.push_back({30, 0, 4, 0.8f, false, false, false});  // F#1 below E2.
  oor_score.measures.push_back(om);
  const auto oor_tabs = overtone::notation::SolveTablature(oor_score, tuning);
  OVT_EXPECT_EQ(oor_tabs.size(), std::size_t{1});
  OVT_EXPECT_EQ(overtone::core::MidiToPitchClass(oor_tabs[0].midi_pitch),
                overtone::core::MidiToPitchClass(30));
  OVT_EXPECT_EQ(
      tuning.open_midi[static_cast<std::size_t>(oor_tabs[0].string_number - 1)] +
          oor_tabs[0].fret,
      oor_tabs[0].midi_pitch);
}

OVT_TEST(TabSolverKeepsTiedNoteOnSameString) {
  const auto tuning = overtone::notation::GuitarStandardTuning();
  overtone::notation::QuantizedScore score;
  score.time_signature = {4, 4};
  score.divisions = 4;
  overtone::notation::QuantizedMeasure m1{1, {{71, 12, 4, 0.8f, true, false, false}}};
  overtone::notation::QuantizedMeasure m2{2, {{71, 16, 4, 0.8f, false, true, false}}};
  score.measures = {m1, m2};

  const auto tabs = overtone::notation::SolveTablature(score, tuning);
  OVT_EXPECT_EQ(tabs.size(), std::size_t{2});
  OVT_EXPECT_EQ(tabs[0].string_number, tabs[1].string_number);
  OVT_EXPECT_EQ(tabs[0].fret, tabs[1].fret);
}

OVT_TEST(MusicXmlWriterValidAndEscaped) {
  overtone::notation::QuantizedScore score;
  score.key = {5, false, -1, 0.92};  // F major (uses flat spelling: Bb).
  score.time_signature = {4, 4};
  score.bpm = 110.0;
  score.divisions = 4;

  overtone::notation::QuantizedMeasure m1;
  m1.number = 1;
  m1.notes.push_back({58, 0, 4, 0.8f, false, false, false});   // Bb3
  m1.notes.push_back({62, 0, 4, 0.8f, false, false, true});    // D4 chord
  m1.notes.push_back({65, 12, 4, 0.8f, true, false, false});   // F4 tied out

  overtone::notation::QuantizedMeasure m2;
  m2.number = 2;
  m2.notes.push_back({65, 16, 4, 0.8f, false, true, false});   // F4 tied in
  score.measures = {m1, m2};

  const auto tabs =
      overtone::notation::SolveTablature(score, overtone::notation::GuitarStandardTuning());

  overtone::notation::MusicXmlOptions opts;
  opts.title = "Rock & Roll <Live>";
  opts.part_name = "Lead & Rhythm <Gtr>";
  opts.include_tab = true;
  opts.tuning = overtone::notation::GuitarStandardTuning();

  const std::string xml = overtone::notation::RenderMusicXml(score, tabs, opts);
  OVT_EXPECT_TRUE(IsWellFormedXml(xml));
  OVT_EXPECT_TRUE(xml.find("version=\"4.0\"") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("<fifths>-1</fifths>") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("<staff-details lines=\"6\">") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("<string>") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("<fret>") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("<chord/>") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("<tie type=\"start\"/>") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("<tie type=\"stop\"/>") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("<alter>-1</alter>") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("Rock &amp; Roll &lt;Live&gt;") != std::string::npos);
  OVT_EXPECT_TRUE(xml.find("Lead &amp; Rhythm &lt;Gtr&gt;") != std::string::npos);

  const std::string tmp_path = "test_musicxml_output.musicxml";
  OVT_EXPECT_TRUE(overtone::notation::WriteMusicXml(tmp_path, score, tabs, opts));
  std::ifstream in(tmp_path, std::ios::binary);
  OVT_EXPECT_TRUE(in.is_open());
  std::stringstream buf;
  buf << in.rdbuf();
  in.close();
  OVT_EXPECT_EQ(buf.str(), xml);
  std::remove(tmp_path.c_str());
}

OVT_TEST(AsciiTabLayout) {
  const std::vector<overtone::core::TabNote> notes = {
      {1, 0, 64, 0, 4, 0.8f},
      {2, 1, 60, 4, 4, 0.8f},
      {4, 2, 52, 8, 4, 0.8f},
      {5, 3, 48, 12, 4, 0.8f},
  };
  const std::string tab = overtone::notation::RenderAsciiTab(
      notes, overtone::notation::GuitarStandardTuning(), 4, 4, 16);
  const auto lines = SplitLines(tab);
  OVT_EXPECT_EQ(lines.size(), std::size_t{6});
  OVT_EXPECT_TRUE(lines[0].rfind("e|", 0) == 0);
  OVT_EXPECT_TRUE(lines[1].rfind("B|", 0) == 0);
  OVT_EXPECT_TRUE(lines[2].rfind("G|", 0) == 0);
  OVT_EXPECT_TRUE(lines[3].rfind("D|", 0) == 0);
  OVT_EXPECT_TRUE(lines[4].rfind("A|", 0) == 0);
  OVT_EXPECT_TRUE(lines[5].rfind("E|", 0) == 0);

  OVT_EXPECT_TRUE(lines[0].find('0') != std::string::npos);
  OVT_EXPECT_TRUE(lines[1].find('1') != std::string::npos);
  OVT_EXPECT_TRUE(lines[3].find('2') != std::string::npos);
  OVT_EXPECT_TRUE(lines[4].find('3') != std::string::npos);
}

OVT_MAIN()

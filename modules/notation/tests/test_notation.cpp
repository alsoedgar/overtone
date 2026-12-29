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

#include "overtone/core/synth.h"
#include "overtone/core/types.h"
#include "overtone/notation/ascii_tab.h"
#include "overtone/notation/beat_tracker.h"
#include "overtone/notation/chord_estimator.h"
#include "overtone/notation/key_estimator.h"
#include "overtone/notation/musicxml_writer.h"
#include "overtone/notation/quantizer.h"
#include "overtone/notation/tab_solver.h"
#include "overtone/test/check.h"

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
  // Note crossing barline from beat 3 (1.5s, tick 12) to beat 5 (2.5s,
  // tick 20).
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
                    tn.string_number <=
                        static_cast<int>(tuning.open_midi.size()));
    OVT_EXPECT_EQ(
        tuning.open_midi[static_cast<std::size_t>(tn.string_number - 1)] +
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
  // Melodic passage around the 12th fret:
  // E5(76)-F#5(78)-G5(79)-E5(76)-B4(71)-E5(76).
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
    OVT_EXPECT_EQ(
        tuning.open_midi[static_cast<std::size_t>(tn.string_number - 1)] +
            tn.fret,
        tn.midi_pitch);
  }
  // Confirm B4 (index 4) stayed near the 12th fret rather than jumping to
  // fret 7.
  OVT_EXPECT_EQ(tabs[4].midi_pitch, 71);
  OVT_EXPECT_EQ(tabs[4].string_number, 2);
  OVT_EXPECT_EQ(tabs[4].fret, 12);

  // Verify out-of-range pitch folding preserves pitch class and tuning
  // invariant.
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
  OVT_EXPECT_EQ(tuning.open_midi[static_cast<std::size_t>(
                    oor_tabs[0].string_number - 1)] +
                    oor_tabs[0].fret,
                oor_tabs[0].midi_pitch);
}

OVT_TEST(TabSolverKeepsTiedNoteOnSameString) {
  const auto tuning = overtone::notation::GuitarStandardTuning();
  overtone::notation::QuantizedScore score;
  score.time_signature = {4, 4};
  score.divisions = 4;
  overtone::notation::QuantizedMeasure m1{
      1, {{71, 12, 4, 0.8f, true, false, false}}};
  overtone::notation::QuantizedMeasure m2{
      2, {{71, 16, 4, 0.8f, false, true, false}}};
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

  const auto tabs = overtone::notation::SolveTablature(
      score, overtone::notation::GuitarStandardTuning());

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
  OVT_EXPECT_TRUE(xml.find("Rock &amp; Roll &lt;Live&gt;") !=
                  std::string::npos);
  OVT_EXPECT_TRUE(xml.find("Lead &amp; Rhythm &lt;Gtr&gt;") !=
                  std::string::npos);

  const std::string tmp_path = "test_musicxml_output.musicxml";
  OVT_EXPECT_TRUE(
      overtone::notation::WriteMusicXml(tmp_path, score, tabs, opts));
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

namespace {

std::string StripAnsi(const std::string& input) {
  std::string out;
  out.reserve(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    if (input[i] == '\x1b' && i + 1 < input.size() && input[i + 1] == '[') {
      i += 2;
      while (i < input.size() && input[i] != 'm') ++i;
      continue;
    }
    out.push_back(input[i]);
  }
  return out;
}

}  // namespace

OVT_TEST(ComputeChromaProfileTriadAndSilence) {
  overtone::core::AudioBuffer silence;
  silence.sample_rate = 44100;
  silence.channels = 1;
  silence.samples.assign(44100, 0.0f);
  const auto zero_chroma = overtone::notation::ComputeChromaProfile(silence);
  for (double v : zero_chroma) {
    OVT_EXPECT_NEAR(v, 0.0, 1e-12);
  }

  const std::vector<overtone::core::SynthNoteSpec> c_triad = {
      {0.0, 1.5, 48, 0.5f, 1},
      {0.0, 1.5, 64, 0.5f, 1},
      {0.0, 1.5, 67, 0.5f, 1},
  };
  const auto audio = overtone::core::SynthNotes(c_triad, 44100, 1.5);
  const auto chroma = overtone::notation::ComputeChromaProfile(audio, 440.0);

  double norm_sq = 0.0;
  double triad_sq = 0.0;
  for (int pc = 0; pc < 12; ++pc) {
    const double v = chroma[static_cast<std::size_t>(pc)];
    norm_sq += v * v;
    if (pc == 0 || pc == 4 || pc == 7) {
      triad_sq += v * v;
      OVT_EXPECT_TRUE(v > 0.35);
    }
  }
  OVT_EXPECT_NEAR(std::sqrt(norm_sq), 1.0, 1e-6);
  OVT_EXPECT_TRUE(triad_sq > 0.90);
}

OVT_TEST(EstimateChordFromPitchClassesTemplatesAndSlash) {
  using overtone::notation::ChordQuality;
  using overtone::notation::EstimateChordFromPitchClasses;

  std::array<double, 12> c_maj{};
  c_maj[0] = 1.0;
  c_maj[4] = 1.0;
  c_maj[7] = 1.0;
  const auto c = EstimateChordFromPitchClasses(c_maj);
  OVT_EXPECT_EQ(static_cast<int>(c.quality),
                static_cast<int>(ChordQuality::kMajor));
  OVT_EXPECT_EQ(c.root_pitch_class, 0);
  OVT_EXPECT_EQ(c.bass_pitch_class, 0);
  OVT_EXPECT_EQ(c.symbol, std::string("C"));
  OVT_EXPECT_TRUE(c.confidence > 0.95f);

  const auto c_over_e = EstimateChordFromPitchClasses(c_maj, 4);
  OVT_EXPECT_EQ(static_cast<int>(c_over_e.quality),
                static_cast<int>(ChordQuality::kMajor));
  OVT_EXPECT_EQ(c_over_e.root_pitch_class, 0);
  OVT_EXPECT_EQ(c_over_e.bass_pitch_class, 4);
  OVT_EXPECT_EQ(c_over_e.symbol, std::string("C/E"));

  std::array<double, 12> a_min{};
  a_min[9] = 1.0;
  a_min[0] = 1.0;
  a_min[4] = 1.0;
  const auto am = EstimateChordFromPitchClasses(a_min);
  OVT_EXPECT_EQ(static_cast<int>(am.quality),
                static_cast<int>(ChordQuality::kMinor));
  OVT_EXPECT_EQ(am.root_pitch_class, 9);
  OVT_EXPECT_EQ(am.symbol, std::string("Am"));

  std::array<double, 12> g7_pc{};
  g7_pc[7] = 1.0;
  g7_pc[11] = 1.0;
  g7_pc[2] = 1.0;
  g7_pc[5] = 1.0;
  const auto g7 = EstimateChordFromPitchClasses(g7_pc);
  OVT_EXPECT_EQ(static_cast<int>(g7.quality),
                static_cast<int>(ChordQuality::kDom7));
  OVT_EXPECT_EQ(g7.root_pitch_class, 7);
  OVT_EXPECT_EQ(g7.symbol, std::string("G7"));

  std::array<double, 12> silence{};
  const auto nc = EstimateChordFromPitchClasses(silence);
  OVT_EXPECT_EQ(static_cast<int>(nc.quality),
                static_cast<int>(ChordQuality::kNone));
  OVT_EXPECT_EQ(nc.symbol, std::string("N/C"));
  OVT_EXPECT_NEAR(nc.confidence, 0.0f, 1e-6f);

  std::array<double, 12> flat_noise;
  flat_noise.fill(1.0);
  const auto nc_noise = EstimateChordFromPitchClasses(flat_noise);
  OVT_EXPECT_EQ(static_cast<int>(nc_noise.quality),
                static_cast<int>(ChordQuality::kNone));
  OVT_EXPECT_EQ(nc_noise.symbol, std::string("N/C"));
}

OVT_TEST(ChordFallbackIncludesPartialFinalBeat) {
  overtone::core::BeatGrid grid;
  grid.bpm = 120.0;
  for (double end : {0.25, 0.75, 1.0}) {
    std::vector<overtone::core::NoteEvent> notes;
    for (int midi : {48, 52, 55}) {
      notes.push_back({0.0, end, midi, 0.85f, 1.0f, "guitar", {}});
    }
    const auto chords = overtone::notation::EstimateChords(notes, grid);
    OVT_EXPECT_TRUE(!chords.empty());
    OVT_EXPECT_NEAR(chords.back().end_sec, end, 1e-6);
  }
}

OVT_TEST(EstimateChordsProgressionSymbolicAndAudio) {
  overtone::core::BeatGrid grid;
  grid.bpm = 120.0;
  grid.time_signature = {4, 4};
  for (int i = 0; i <= 16; ++i) {
    grid.beats_sec.push_back(static_cast<double>(i) * 0.5);
  }

  // C -> G -> Am -> F, 2 seconds (4 beats) per chord.
  const std::vector<std::vector<int>> prog = {
      {48, 52, 55, 60},  // C
      {43, 55, 59, 62},  // G
      {45, 52, 57, 60},  // Am
      {41, 53, 57, 60},  // F
  };
  std::vector<overtone::core::NoteEvent> notes;
  std::vector<overtone::core::SynthNoteSpec> synth_specs;
  for (std::size_t i = 0; i < prog.size(); ++i) {
    const double t0 = static_cast<double>(i) * 2.0;
    const double t1 = t0 + 2.0;
    for (int midi : prog[i]) {
      notes.push_back({t0, t1, midi, 0.85f, 1.0f, "guitar", {}});
      synth_specs.push_back({t0, t1, midi, 0.35f, 3});
    }
  }

  overtone::notation::ChordEstimatorConfig cfg;
  cfg.beats_per_chord = 1;
  cfg.min_confidence = 0.35f;
  cfg.transition_penalty = 0.15f;

  const auto sym_chords = overtone::notation::EstimateChords(notes, grid, cfg);
  OVT_EXPECT_EQ(sym_chords.size(), std::size_t{4});
  OVT_EXPECT_EQ(sym_chords[0].symbol, std::string("C"));
  OVT_EXPECT_EQ(sym_chords[1].symbol, std::string("G"));
  OVT_EXPECT_EQ(sym_chords[2].symbol, std::string("Am"));
  OVT_EXPECT_EQ(sym_chords[3].symbol, std::string("F"));

  const auto audio = overtone::core::SynthNotes(synth_specs, 44100, 8.0);
  const auto aud_chords =
      overtone::notation::EstimateChordsFromAudio(audio, grid, cfg);
  OVT_EXPECT_EQ(aud_chords.size(), std::size_t{4});
  OVT_EXPECT_EQ(aud_chords[0].symbol, std::string("C"));
  OVT_EXPECT_EQ(aud_chords[1].symbol, std::string("G"));
  OVT_EXPECT_EQ(aud_chords[2].symbol, std::string("Am"));
  OVT_EXPECT_EQ(aud_chords[3].symbol, std::string("F"));
}

OVT_TEST(MusicXmlWriterHarmonyChords) {
  overtone::notation::QuantizedScore score;
  score.key = {0, false, 0, 0.9};
  score.time_signature = {4, 4};
  score.bpm = 120.0;
  score.divisions = 4;

  overtone::notation::QuantizedMeasure m1;
  m1.number = 1;
  m1.notes.push_back({60, 0, 16, 0.8f, false, false, false});
  overtone::notation::QuantizedMeasure m2;
  m2.number = 2;
  m2.notes.push_back({55, 16, 8, 0.8f, false, false, false});
  m2.notes.push_back({57, 24, 8, 0.8f, false, false, false});
  score.measures = {m1, m2};

  overtone::notation::ChordEvent c_over_e;
  c_over_e.start_sec = 0.0;
  c_over_e.end_sec = 1.0;
  c_over_e.root_pitch_class = 0;
  c_over_e.bass_pitch_class = 4;
  c_over_e.quality = overtone::notation::ChordQuality::kMajor;
  c_over_e.symbol = "C/E";

  overtone::notation::ChordEvent g7;
  g7.start_sec = 1.0;
  g7.end_sec = 2.0;
  g7.root_pitch_class = 7;
  g7.bass_pitch_class = 7;
  g7.quality = overtone::notation::ChordQuality::kDom7;
  g7.symbol = "G7";

  overtone::notation::ChordEvent am;
  am.start_sec = 2.0;
  am.end_sec = 4.0;
  am.root_pitch_class = 9;
  am.bass_pitch_class = 9;
  am.quality = overtone::notation::ChordQuality::kMinor;
  am.symbol = "Am";

  overtone::notation::MusicXmlOptions opts_off;
  opts_off.include_chords = false;
  opts_off.chords = {c_over_e, g7, am};
  const std::string xml_off =
      overtone::notation::RenderMusicXml(score, {}, opts_off);
  const std::string xml_default = overtone::notation::RenderMusicXml(score, {});
  OVT_EXPECT_EQ(xml_off, xml_default);
  OVT_EXPECT_TRUE(xml_off.find("<harmony>") == std::string::npos);

  overtone::notation::MusicXmlOptions opts_on;
  opts_on.include_chords = true;
  opts_on.chords = {c_over_e, g7, am};
  const std::string xml_on =
      overtone::notation::RenderMusicXml(score, {}, opts_on);
  OVT_EXPECT_TRUE(IsWellFormedXml(xml_on));
  OVT_EXPECT_TRUE(xml_on.find("<harmony>") != std::string::npos);
  OVT_EXPECT_TRUE(xml_on.find("<root-step>C</root-step>") != std::string::npos);
  OVT_EXPECT_TRUE(xml_on.find("<kind>major</kind>") != std::string::npos);
  OVT_EXPECT_TRUE(xml_on.find("<bass>") != std::string::npos);
  OVT_EXPECT_TRUE(xml_on.find("<bass-step>E</bass-step>") != std::string::npos);
  OVT_EXPECT_TRUE(xml_on.find("<root-step>G</root-step>") != std::string::npos);
  OVT_EXPECT_TRUE(xml_on.find("<kind>dominant</kind>") != std::string::npos);
  OVT_EXPECT_TRUE(xml_on.find("<root-step>A</root-step>") != std::string::npos);
  OVT_EXPECT_TRUE(xml_on.find("<kind>minor</kind>") != std::string::npos);
  OVT_EXPECT_TRUE(xml_on.find("<backup>") != std::string::npos);
  OVT_EXPECT_TRUE(xml_on.find("<forward>") != std::string::npos);
}

OVT_TEST(ScrollingAsciiTabWindowPlayheadAndCollisions) {
  const std::vector<overtone::core::TabNote> notes = {
      {1, 12, 76, 4, 1, 0.8f},
      {1, 14, 78, 5, 1, 0.8f},
      {2, 10, 69, 20, 2, 0.8f},
      {6, 3, 43, 40, 4, 0.8f},  // Outside [0, 32) window.
  };

  overtone::notation::ScrollingTabOptions opts;
  opts.start_tick = 0;
  opts.window_ticks = 32;
  opts.playhead_tick = 5;
  opts.max_width_chars = 60;
  opts.use_ansi = false;
  opts.show_beat_ruler = true;

  const std::string plain = overtone::notation::RenderScrollingAsciiTab(
      notes, overtone::notation::GuitarStandardTuning(), 4, 4, opts);
  OVT_EXPECT_TRUE(plain.find("\x1b[") == std::string::npos);
  const auto plain_lines = SplitLines(plain);
  // Ruler + 6 strings + playhead marker line.
  OVT_EXPECT_EQ(plain_lines.size(), std::size_t{8});
  for (const auto& line : plain_lines) {
    OVT_EXPECT_TRUE(static_cast<int>(line.size()) <= opts.max_width_chars);
  }
  OVT_EXPECT_TRUE(plain_lines[1].find("12-14") != std::string::npos);
  OVT_EXPECT_TRUE(plain_lines[2].find("10") != std::string::npos);
  OVT_EXPECT_TRUE(plain_lines[6].find('3') == std::string::npos);
  const auto caret_pos = plain_lines[7].find('^');
  OVT_EXPECT_TRUE(caret_pos != std::string::npos);
  OVT_EXPECT_EQ(plain_lines[1][caret_pos], '1');

  // ANSI highlight enabled preserves visible line width.
  opts.use_ansi = true;
  const std::string ansi = overtone::notation::RenderScrollingAsciiTab(
      notes, overtone::notation::GuitarStandardTuning(), 4, 4, opts);
  OVT_EXPECT_TRUE(ansi.find("\x1b[") != std::string::npos);
  OVT_EXPECT_TRUE(ansi.find("\x1b[0m") != std::string::npos);
  const auto ansi_lines = SplitLines(ansi);
  OVT_EXPECT_EQ(ansi_lines.size(), std::size_t{8});
  for (const auto& line : ansi_lines) {
    OVT_EXPECT_TRUE(static_cast<int>(StripAnsi(line).size()) <=
                    opts.max_width_chars);
  }

  // Scrolled window exposes tick 40 and hides ticks 4..5 and playhead.
  opts.start_tick = 24;
  opts.window_ticks = 20;
  opts.playhead_tick = -1;
  opts.use_ansi = false;
  opts.show_beat_ruler = false;
  const std::string scrolled = overtone::notation::RenderScrollingAsciiTab(
      notes, overtone::notation::GuitarStandardTuning(), 4, 4, opts);
  const auto scrolled_lines = SplitLines(scrolled);
  OVT_EXPECT_EQ(scrolled_lines.size(), std::size_t{6});
  OVT_EXPECT_TRUE(scrolled_lines[0].find("12") == std::string::npos);
  OVT_EXPECT_TRUE(scrolled_lines[5].find('3') != std::string::npos);

  // Compressed window clamps width and preserves adjacent two-digit frets.
  overtone::notation::ScrollingTabOptions tight_opts;
  tight_opts.start_tick = 0;
  tight_opts.window_ticks = 64;
  tight_opts.playhead_tick = 8;
  tight_opts.max_width_chars = 36;
  tight_opts.use_ansi = false;
  tight_opts.show_beat_ruler = true;
  const std::vector<overtone::core::TabNote> tight_notes = {
      {1, 12, 76, 8, 1, 0.8f},
      {1, 14, 78, 9, 1, 0.8f},
  };
  const std::string tight = overtone::notation::RenderScrollingAsciiTab(
      tight_notes, overtone::notation::GuitarStandardTuning(), 4, 4,
      tight_opts);
  const auto tight_lines = SplitLines(tight);
  OVT_EXPECT_EQ(tight_lines.size(), std::size_t{8});
  for (const auto& line : tight_lines) {
    OVT_EXPECT_TRUE(static_cast<int>(line.size()) <=
                    tight_opts.max_width_chars);
  }
  OVT_EXPECT_TRUE(tight_lines[1].find("12") != std::string::npos);
  OVT_EXPECT_TRUE(tight_lines[1].find("14") != std::string::npos);
}

OVT_TEST(ChordEstimatorLeadingBeatAndDetunedA432) {
  // Leading audio before first detected beat (beat 0 at 0.5s).
  overtone::core::BeatGrid grid;
  grid.bpm = 120.0;
  grid.time_signature = {4, 4};
  grid.beats_sec = {0.5, 1.0, 1.5, 2.0};

  // Synthesize C major tuned to A4 = 432 Hz starting at t = 0.0.
  const double scale = 432.0 / 440.0;
  const std::vector<int> c_maj = {48, 52, 55, 60};
  overtone::core::AudioBuffer audio;
  audio.sample_rate = 44100;
  audio.channels = 1;
  audio.samples.assign(static_cast<std::size_t>(2.0 * 44100), 0.0f);
  constexpr double kTwoPi = 6.28318530717958647692;
  for (std::size_t i = 0; i < audio.samples.size(); ++i) {
    const double t = static_cast<double>(i) / 44100.0;
    double v = 0.0;
    for (int midi : c_maj) {
      const double f = overtone::core::MidiToHz(midi) * scale;
      v += 0.2 * std::sin(kTwoPi * f * t) +
           0.08 * std::sin(kTwoPi * 2.0 * f * t);
    }
    audio.samples[i] = static_cast<float>(v);
  }

  overtone::notation::ChordEstimatorConfig cfg;
  cfg.reference_a4_hz = 432.0;
  const auto chords =
      overtone::notation::EstimateChordsFromAudio(audio, grid, cfg);
  OVT_EXPECT_TRUE(!chords.empty());
  OVT_EXPECT_NEAR(chords.front().start_sec, 0.0, 1e-6);
  OVT_EXPECT_EQ(chords.front().symbol, std::string("C"));

  const auto key = overtone::notation::EstimateKeyFromAudio(audio, 432.0);
  OVT_EXPECT_EQ(key.tonic_pitch_class, 0);
  OVT_EXPECT_EQ(key.is_minor, false);
}

OVT_TEST(ChordEstimatorIgnoresTinyTrailingBassOverlap) {
  overtone::core::BeatGrid grid;
  grid.bpm = 120.0;
  grid.time_signature = {4, 4};
  grid.beats_sec = {0.0, 0.5, 1.0, 1.5, 2.0};

  // Beat 0..1s: C major (C3, E3, G3), with E3 bleeding only 2 ms past 1.0s.
  // Beat 1..2s: G major (G3, B3, D4). Should NOT become G/E!
  const std::vector<overtone::core::NoteEvent> notes = {
      {0.0, 1.0, 48, 0.8f, 1.0f, "piano", {}},
      {0.0, 1.002, 52, 0.8f, 1.0f, "piano", {}},  // 2 ms overlap tail
      {0.0, 1.0, 55, 0.8f, 1.0f, "piano", {}},
      {1.0, 2.0, 55, 0.8f, 1.0f, "piano", {}},
      {1.0, 2.0, 59, 0.8f, 1.0f, "piano", {}},
      {1.0, 2.0, 62, 0.8f, 1.0f, "piano", {}},
  };
  const auto chords = overtone::notation::EstimateChords(notes, grid);
  OVT_EXPECT_EQ(chords.size(), std::size_t{2});
  OVT_EXPECT_EQ(chords[0].symbol, std::string("C"));
  OVT_EXPECT_EQ(chords[1].symbol, std::string("G"));
  OVT_EXPECT_EQ(chords[1].bass_pitch_class, 7);
}

OVT_TEST(MusicXmlUsesBeatGridForHarmonyPlacement) {
  overtone::notation::QuantizedScore score;
  score.key = {0, false, 0, 0.9};
  score.time_signature = {4, 4};
  score.bpm = 120.0;
  score.divisions = 4;
  overtone::notation::QuantizedMeasure m1{
      1, {{60, 0, 16, 0.8f, false, false, false}}};
  overtone::notation::QuantizedMeasure m2{
      2, {{67, 16, 16, 0.8f, false, false, false}}};
  score.measures = {m1, m2};

  // Beat 4 (measure 2 start) occurs at 3.0s instead of constant-BPM 2.0s.
  overtone::notation::ChordEvent g_chord;
  g_chord.start_sec = 3.0;
  g_chord.end_sec = 4.0;
  g_chord.root_pitch_class = 7;
  g_chord.bass_pitch_class = 7;
  g_chord.quality = overtone::notation::ChordQuality::kMajor;
  g_chord.symbol = "G";

  overtone::notation::MusicXmlOptions opts;
  opts.include_chords = true;
  opts.chords = {g_chord};
  opts.beats_sec = {0.0, 0.75, 1.5, 2.25, 3.0, 3.75};

  const std::string xml = overtone::notation::RenderMusicXml(score, {}, opts);
  OVT_EXPECT_TRUE(IsWellFormedXml(xml));
  const auto m2_pos = xml.find("<measure number=\"2\">");
  const auto h_pos = xml.find("<harmony>");
  OVT_EXPECT_TRUE(m2_pos != std::string::npos);
  OVT_EXPECT_TRUE(h_pos != std::string::npos);
  OVT_EXPECT_TRUE(h_pos > m2_pos);
}

OVT_TEST(TabSolverDropDMidHighMultiStringVoicing) {
  const auto tuning = overtone::notation::GuitarDropDTuning();
  overtone::notation::QuantizedScore score;
  score.time_signature = {4, 4};
  score.divisions = 4;
  score.bpm = 120.0;

  overtone::notation::QuantizedMeasure m1;
  m1.number = 1;
  // Mid/high Em triad (E4, G4, B4) followed by descending melody notes.
  m1.notes.push_back({64, 0, 4, 0.8f, false, false, false});
  m1.notes.push_back({67, 0, 4, 0.8f, false, false, true});
  m1.notes.push_back({71, 0, 4, 0.8f, false, false, true});
  const std::vector<int> melody = {74, 71, 69, 67, 64};
  for (std::size_t i = 0; i < melody.size(); ++i) {
    m1.notes.push_back({melody[i], static_cast<int>(4 + i * 2), 2, 0.8f,
                        false, false, false});
  }
  score.measures.push_back(m1);

  const auto tabs = overtone::notation::SolveTablature(score, tuning);
  OVT_EXPECT_EQ(tabs.size(), 3 + melody.size());

  std::set<int> used_strings;
  std::set<int> chord_strings;
  int chord_min_fret = std::numeric_limits<int>::max();
  int chord_max_fret = -1;
  for (const auto& tn : tabs) {
    OVT_EXPECT_TRUE(tn.string_number >= 1 &&
                    tn.string_number <=
                        static_cast<int>(tuning.open_midi.size()));
    OVT_EXPECT_EQ(
        tuning.open_midi[static_cast<std::size_t>(tn.string_number - 1)] +
            tn.fret,
        tn.midi_pitch);
    used_strings.insert(tn.string_number);
    if (tn.tick == 0) {
      OVT_EXPECT_TRUE(chord_strings.insert(tn.string_number).second);
      if (tn.fret > 0) {
        chord_min_fret = std::min(chord_min_fret, tn.fret);
        chord_max_fret = std::max(chord_max_fret, tn.fret);
      }
    }
  }
  // Should voice the Em triad cleanly across strings 1-3 in a tight box
  // rather than funneling mid/high notes onto high e (string 1).
  OVT_EXPECT_EQ(chord_strings.size(), std::size_t{3});
  OVT_EXPECT_TRUE(chord_max_fret >= chord_min_fret);
  OVT_EXPECT_TRUE((chord_max_fret - chord_min_fret) <= 4);
  OVT_EXPECT_TRUE(used_strings.size() >= 3);
}

OVT_MAIN()

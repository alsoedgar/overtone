#include "overtone/analysis/json_writer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "overtone/analysis/live_analyzer.h"
#include "overtone/core/types.h"

namespace overtone::analysis {
namespace {

void AppendNumber(std::ostringstream& out, double value, int precision = 4) {
  if (!std::isfinite(value)) {
    out << "null";
    return;
  }
  out << std::fixed << std::setprecision(precision) << value;
}

void AppendQuoted(std::ostringstream& out, const std::string& s) {
  out << '"' << EscapeJsonString(s) << '"';
}

void AppendFloatArray(std::ostringstream& out, const std::vector<float>& vals,
                      int precision = 2) {
  out << '[';
  for (std::size_t i = 0; i < vals.size(); ++i) {
    if (i > 0) out << ',';
    AppendNumber(out, static_cast<double>(vals[i]), precision);
  }
  out << ']';
}

void AppendIntArray(std::ostringstream& out, const std::vector<int>& vals) {
  out << '[';
  for (std::size_t i = 0; i < vals.size(); ++i) {
    if (i > 0) out << ',';
    out << vals[i];
  }
  out << ']';
}

void AppendDoubleArray(std::ostringstream& out, const std::vector<double>& vals,
                       int precision = 4) {
  out << '[';
  for (std::size_t i = 0; i < vals.size(); ++i) {
    if (i > 0) out << ',';
    AppendNumber(out, vals[i], precision);
  }
  out << ']';
}

void AppendKeySignature(std::ostringstream& out,
                        const overtone::core::KeySignature& key) {
  out << "{\"name\":";
  AppendQuoted(out, key.Name());
  out << ",\"tonic_pitch_class\":" << key.tonic_pitch_class
      << ",\"is_minor\":" << (key.is_minor ? "true" : "false")
      << ",\"fifths\":" << key.fifths << ",\"correlation\":";
  AppendNumber(out, key.correlation, 3);
  out << '}';
}

void AppendQuantizedNotes(
    std::ostringstream& out,
    const std::vector<overtone::notation::QuantizedNote>& notes) {
  out << '[';
  for (std::size_t i = 0; i < notes.size(); ++i) {
    if (i > 0) out << ',';
    const auto& qn = notes[i];
    out << "{\"midi_pitch\":" << qn.midi_pitch
        << ",\"start_tick\":" << qn.start_tick
        << ",\"duration_ticks\":" << qn.duration_ticks
        << ",\"velocity\":";
    AppendNumber(out, qn.velocity, 3);
    out << ",\"tie_start\":" << (qn.tie_start ? "true" : "false")
        << ",\"tie_stop\":" << (qn.tie_stop ? "true" : "false")
        << ",\"is_chord\":" << (qn.is_chord ? "true" : "false") << '}';
  }
  out << ']';
}

const char* ChordQualityToString(overtone::notation::ChordQuality q) {
  switch (q) {
    case overtone::notation::ChordQuality::kMajor:
      return "major";
    case overtone::notation::ChordQuality::kMinor:
      return "minor";
    case overtone::notation::ChordQuality::kDim:
      return "diminished";
    case overtone::notation::ChordQuality::kAug:
      return "augmented";
    case overtone::notation::ChordQuality::kSus2:
      return "sus2";
    case overtone::notation::ChordQuality::kSus4:
      return "sus4";
    case overtone::notation::ChordQuality::kMaj7:
      return "maj7";
    case overtone::notation::ChordQuality::kDom7:
      return "dom7";
    case overtone::notation::ChordQuality::kMin7:
      return "min7";
    case overtone::notation::ChordQuality::kHalfDim7:
      return "half_dim7";
    case overtone::notation::ChordQuality::kDim7:
      return "dim7";
    case overtone::notation::ChordQuality::kPower5:
      return "power5";
    case overtone::notation::ChordQuality::kNone:
      return "none";
  }
  return "none";
}

void AppendPitchBends(
    std::ostringstream& out,
    const std::vector<overtone::core::PitchBendPoint>& bends) {
  out << '[';
  for (std::size_t j = 0; j < bends.size(); ++j) {
    if (j > 0) out << ',';
    out << "{\"time_sec\":";
    AppendNumber(out, bends[j].time_sec, 4);
    out << ",\"cents\":";
    AppendNumber(out, bends[j].cents, 2);
    out << '}';
  }
  out << ']';
}

const std::vector<overtone::core::PitchBendPoint>* FindTabPitchBends(
    const overtone::core::TabNote& tn, double tab_time_sec,
    const std::vector<overtone::core::NoteEvent>& notes) {
  constexpr double kMatchTolSec = 0.14;
  const overtone::core::NoteEvent* best = nullptr;
  double best_dist = kMatchTolSec;
  for (const auto& n : notes) {
    if (n.midi_pitch != tn.midi_pitch) continue;
    const double d = std::abs(n.start_sec - tab_time_sec);
    if (d <= best_dist) {
      best_dist = d;
      best = &n;
    }
  }
  if (best != nullptr && !best->pitch_bends.empty()) {
    return &best->pitch_bends;
  }
  return nullptr;
}

void AppendTabNotes(
    std::ostringstream& out,
    const std::vector<overtone::core::TabNote>& tab_notes,
    const LiveAnalyzer* analyzer = nullptr) {
  out << '[';
  for (std::size_t i = 0; i < tab_notes.size(); ++i) {
    if (i > 0) out << ',';
    const auto& tn = tab_notes[i];
    out << "{\"string_number\":" << tn.string_number
        << ",\"fret\":" << tn.fret
        << ",\"midi_pitch\":" << tn.midi_pitch
        << ",\"tick\":" << tn.tick
        << ",\"duration_ticks\":" << tn.duration_ticks
        << ",\"velocity\":";
    AppendNumber(out, tn.velocity, 3);
    if (analyzer != nullptr) {
      out << ",\"pitch_bends\":";
      const auto* bends = FindTabPitchBends(
          tn, analyzer->TickToSec(tn.tick), analyzer->target_notes());
      if (bends != nullptr) {
        AppendPitchBends(out, *bends);
      } else {
        out << "[]";
      }
    }
    out << '}';
  }
  out << ']';
}

}  // namespace

std::string EscapeJsonString(const std::string& input) {
  std::string out;
  out.reserve(input.size() + 8);
  for (unsigned char c : input) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[(c >> 4) & 0x0F]);
          out.push_back(kHex[c & 0x0F]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

std::string SnapshotToJson(const AnalysisSnapshot& s) {
  std::ostringstream out;
  out << '{';
  out << "\"frame_index\":" << s.frame_index << ',';
  out << "\"track_title\":";
  AppendQuoted(out, s.track_title);
  out << ",\"separator_name\":";
  AppendQuoted(out, s.separator_name);
  out << ",\"transcriber_name\":";
  AppendQuoted(out, s.transcriber_name);
  out << ",\"time_sec\":";
  AppendNumber(out, s.time_sec, 4);
  out << ",\"total_duration_sec\":";
  AppendNumber(out, s.total_duration_sec, 4);
  out << ",\"reference_a4_hz\":";
  AppendNumber(out, s.reference_a4_hz, 2);
  out << ",\"tuning_cents_offset\":";
  AppendNumber(out, s.tuning_cents_offset, 2);
  out << ",\"rms\":";
  AppendNumber(out, s.rms, 4);
  out << ",\"peak\":";
  AppendNumber(out, s.peak, 4);
  out << ",\"db_fs\":";
  AppendNumber(out, s.db_fs, 2);
  out << ",\"waveform_peaks\":";
  AppendFloatArray(out, s.waveform_peaks, 3);

  out << ",\"spectrum\":{\"sample_rate\":" << s.spectrum.sample_rate
      << ",\"fft_size\":" << s.spectrum.fft_size << ",\"min_hz\":";
  AppendNumber(out, s.spectrum.min_hz, 1);
  out << ",\"max_hz\":";
  AppendNumber(out, s.spectrum.max_hz, 1);
  out << ",\"freq_hz\":";
  AppendFloatArray(out, s.spectrum.freq_hz, 1);
  out << ",\"fft_db\":";
  AppendFloatArray(out, s.spectrum.fft_db, 1);
  out << '}';

  out << ",\"decomposition\":{\"backend\":";
  AppendQuoted(out, s.decomposition.backend);
  out << ",\"harmonic_rms\":";
  AppendNumber(out, s.decomposition.harmonic_rms, 4);
  out << ",\"percussive_rms\":";
  AppendNumber(out, s.decomposition.percussive_rms, 4);
  out << ",\"noise_rms\":";
  AppendNumber(out, s.decomposition.noise_rms, 4);
  out << ",\"harmonic_ratio\":";
  AppendNumber(out, s.decomposition.harmonic_ratio, 4);
  out << ",\"percussive_ratio\":";
  AppendNumber(out, s.decomposition.percussive_ratio, 4);
  out << ",\"noise_ratio\":";
  AppendNumber(out, s.decomposition.noise_ratio, 4);
  out << ",\"spectral_flatness\":";
  AppendNumber(out, s.decomposition.spectral_flatness, 4);
  out << ",\"stems\":[";
  for (std::size_t i = 0; i < s.decomposition.stems.size(); ++i) {
    if (i > 0) out << ',';
    const auto& st = s.decomposition.stems[i];
    out << "{\"name\":";
    AppendQuoted(out, st.name);
    out << ",\"rms\":";
    AppendNumber(out, st.rms, 4);
    out << ",\"peak\":";
    AppendNumber(out, st.peak, 4);
    out << ",\"db_fs\":";
    AppendNumber(out, st.db_fs, 2);
    out << ",\"energy_ratio\":";
    AppendNumber(out, st.energy_ratio, 4);
    out << ",\"detected\":" << (st.detected ? "true" : "false");
    out << ",\"spectrum_db\":";
    AppendFloatArray(out, st.spectrum_db, 1);
    out << '}';
  }
  out << "]}";

  out << ",\"dominant_freqs\":[";
  for (std::size_t i = 0; i < s.dominant_freqs.size(); ++i) {
    if (i > 0) out << ',';
    const auto& d = s.dominant_freqs[i];
    out << "{\"freq_hz\":";
    AppendNumber(out, d.freq_hz, 2);
    out << ",\"midi\":";
    AppendNumber(out, d.midi, 2);
    out << ",\"nearest_midi\":" << d.nearest_midi << ",\"note_name\":";
    AppendQuoted(out, d.note_name);
    out << ",\"cents_error\":";
    AppendNumber(out, d.cents_error, 2);
    out << ",\"magnitude\":";
    AppendNumber(out, d.magnitude, 4);
    out << ",\"db_fs\":";
    AppendNumber(out, d.db_fs, 1);
    out << ",\"bin_index\":" << d.bin_index << '}';
  }
  out << ']';

  out << ",\"active_notes\":[";
  for (std::size_t i = 0; i < s.active_notes.size(); ++i) {
    if (i > 0) out << ',';
    const auto& n = s.active_notes[i];
    out << "{\"midi_pitch\":" << n.midi_pitch << ",\"note_name\":";
    AppendQuoted(out, n.note_name);
    out << ",\"freq_hz\":";
    AppendNumber(out, n.freq_hz, 2);
    out << ",\"start_sec\":";
    AppendNumber(out, n.start_sec, 3);
    out << ",\"end_sec\":";
    AppendNumber(out, n.end_sec, 3);
    out << ",\"velocity\":";
    AppendNumber(out, n.velocity, 3);
    out << ",\"confidence\":";
    AppendNumber(out, n.confidence, 3);
    out << ",\"instrument\":";
    AppendQuoted(out, n.instrument);
    out << ",\"is_active_now\":" << (n.is_active_now ? "true" : "false") << '}';
  }
  out << ']';

  out << ",\"chord\":{\"symbol\":";
  AppendQuoted(out, s.chord.symbol);
  out << ",\"quality\":";
  AppendQuoted(out, ChordQualityToString(s.chord.quality));
  out << ",\"root_pitch_class\":" << s.chord.root_pitch_class
      << ",\"bass_pitch_class\":" << s.chord.bass_pitch_class
      << ",\"confidence\":";
  AppendNumber(out, s.chord.confidence, 3);
  out << ",\"pitch_classes\":";
  AppendIntArray(out, s.chord.pitch_classes);
  out << '}';

  out << ",\"tempo_bpm\":";
  AppendNumber(out, s.tempo_bpm, 2);
  out << ",\"key\":";
  AppendKeySignature(out, s.key);

  out << ",\"notation\":{\"divisions\":" << s.notation.divisions
      << ",\"beats_per_measure\":" << s.notation.beats_per_measure
      << ",\"beat_type\":" << s.notation.beat_type
      << ",\"start_tick\":" << s.notation.start_tick
      << ",\"playhead_tick\":" << s.notation.playhead_tick
      << ",\"window_ticks\":" << s.notation.window_ticks
      << ",\"total_ticks\":" << s.notation.total_ticks
      << ",\"tuning_name\":";
  AppendQuoted(out, s.notation.tuning_name);
  out << ",\"open_midi\":";
  AppendIntArray(out, s.notation.open_midi);
  out << ",\"notes\":";
  AppendQuantizedNotes(out, s.notation.notes);
  out << ",\"tab_notes\":";
  AppendTabNotes(out, s.notation.tab_notes);
  out << ",\"scrolling_ascii_tab\":";
  AppendQuoted(out, s.notation.scrolling_ascii_tab);
  out << "}}";
  return out.str();
}

void AppendPipelineProviders(std::ostream& out, const LiveAnalyzer& analyzer) {
  out << "\"provider\":\"" << EscapeJsonString(analyzer.active_onnx_provider())
      << "\",\"separator_provider\":\""
      << EscapeJsonString(analyzer.separator_provider())
      << "\",\"transcriber_provider\":\""
      << EscapeJsonString(analyzer.transcriber_provider())
      << "\",\"separator_fallback_from\":\""
      << EscapeJsonString(analyzer.separator_fallback_from())
      << "\",\"transcriber_fallback_from\":\""
      << EscapeJsonString(analyzer.transcriber_fallback_from()) << '"';
}

std::string FullScoreToJson(const LiveAnalyzer& analyzer) {
  std::vector<overtone::notation::QuantizedNote> quantized_notes;
  for (const auto& measure : analyzer.score().measures) {
    quantized_notes.insert(quantized_notes.end(), measure.notes.begin(),
                           measure.notes.end());
  }

  std::ostringstream out;
  out << "{\"title\":";
  AppendQuoted(out, analyzer.title());
  out << ",\"separator_name\":";
  AppendQuoted(out, analyzer.separator_name());
  out << ",\"transcriber_name\":";
  AppendQuoted(out, analyzer.transcriber_name());
  out << ",\"fallback_note\":";
  AppendQuoted(out, analyzer.fallback_note());
  out << ",\"duration_sec\":";
  AppendNumber(out, analyzer.duration_sec(), 4);
  out << ",\"tempo_bpm\":";
  AppendNumber(out, analyzer.tempo_bpm(), 2);
  out << ",\"divisions\":" << std::max(1, analyzer.score().divisions)
      << ",\"beats_per_measure\":"
      << std::max(1, analyzer.score().time_signature.numerator)
      << ",\"beat_type\":"
      << std::max(1, analyzer.score().time_signature.denominator)
      << ",\"total_ticks\":" << analyzer.total_ticks()
      << ",\"tuning_name\":";
  AppendQuoted(out, analyzer.tuning().name);
  out << ",\"open_midi\":";
  AppendIntArray(out, analyzer.tuning().open_midi);
  out << ",\"max_fret\":" << analyzer.max_fret()
      << ",\"beats_sec\":";
  AppendDoubleArray(out, analyzer.beat_grid().beats_sec, 4);
  out << ",\"key\":";
  AppendKeySignature(out, analyzer.key());

  out << ",\"notes\":[";
  const auto& notes = analyzer.target_notes();
  for (std::size_t i = 0; i < notes.size(); ++i) {
    if (i > 0) out << ',';
    const auto& n = notes[i];
    out << "{\"midi_pitch\":" << n.midi_pitch << ",\"note_name\":";
    AppendQuoted(out, overtone::core::MidiToNoteName(n.midi_pitch));
    out << ",\"start_sec\":";
    AppendNumber(out, n.start_sec, 4);
    out << ",\"end_sec\":";
    AppendNumber(out, n.end_sec, 4);
    out << ",\"velocity\":";
    AppendNumber(out, n.velocity, 3);
    out << ",\"confidence\":";
    AppendNumber(out, n.confidence, 3);
    out << ",\"instrument\":";
    AppendQuoted(out, n.instrument);
    out << ",\"pitch_bends\":";
    AppendPitchBends(out, n.pitch_bends);
    out << '}';
  }
  out << "],\"quantized_notes\":";
  AppendQuantizedNotes(out, quantized_notes);
  out << ",\"tab_notes\":";
  AppendTabNotes(out, analyzer.tab_notes(), &analyzer);

  out << ",\"chords\":[";
  const auto& chords = analyzer.chords();
  for (std::size_t i = 0; i < chords.size(); ++i) {
    if (i > 0) out << ',';
    const auto& ch = chords[i];
    out << "{\"start_sec\":";
    AppendNumber(out, ch.start_sec, 4);
    out << ",\"end_sec\":";
    AppendNumber(out, ch.end_sec, 4);
    out << ",\"symbol\":";
    AppendQuoted(out, ch.symbol);
    out << ",\"quality\":";
    AppendQuoted(out, ChordQualityToString(ch.quality));
    out << ",\"root_pitch_class\":" << ch.root_pitch_class
        << ",\"bass_pitch_class\":" << ch.bass_pitch_class
        << ",\"confidence\":";
    AppendNumber(out, ch.confidence, 3);
    out << ",\"pitch_classes\":";
    AppendIntArray(out, ch.pitch_classes);
    out << '}';
  }
  out << "],\"vocal_phrases\":[";
  const auto& phrases = analyzer.vocal_phrases();
  for (std::size_t i = 0; i < phrases.size(); ++i) {
    if (i > 0) out << ',';
    out << "{\"start_sec\":";
    AppendNumber(out, phrases[i].start_sec, 4);
    out << ",\"end_sec\":";
    AppendNumber(out, phrases[i].end_sec, 4);
    out << '}';
  }
  out << "],\"stem_presence\":{";
  bool first_pres = true;
  for (const auto& [name, detected] : analyzer.stem_presence()) {
    if (!first_pres) out << ',';
    first_pres = false;
    AppendQuoted(out, name);
    out << ':' << (detected ? "true" : "false");
  }
  out << "},\"stem_confidence\":{";
  bool first_conf = true;
  for (const auto& [name, conf] : analyzer.stem_confidence()) {
    if (!first_conf) out << ',';
    first_conf = false;
    AppendQuoted(out, name);
    out << ':';
    AppendNumber(out, conf, 4);
  }
  out << '}';
  const auto detected_stems = analyzer.detected_stems();
  out << ",\"detected_stems\":[";
  for (std::size_t i = 0; i < detected_stems.size(); ++i) {
    if (i > 0) out << ',';
    AppendQuoted(out, detected_stems[i]);
  }
  out << ']';
  const int sample_rate =
      analyzer.mix().sample_rate > 0 ? analyzer.mix().sample_rate : 16000;
  out << ",\"pipeline_info\":{\"fft_size\":" << analyzer.config().fft_size
      << ",\"hop_size\":" << analyzer.config().hop_size
      << ",\"sample_rate\":" << sample_rate
      << ",\"separator\":";
  AppendQuoted(out, analyzer.separator_name());
  out << ",\"transcriber\":";
  AppendQuoted(out, analyzer.transcriber_name());
  out << ',';
  AppendPipelineProviders(out, analyzer);
  out << ",\"note_count\":" << notes.size() << "}}";
  return out.str();
}

}  // namespace overtone::analysis

#include "overtone/analysis/json_writer.h"

#include <cmath>
#include <iomanip>
#include <sstream>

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
  out << ",\"root_pitch_class\":" << s.chord.root_pitch_class
      << ",\"bass_pitch_class\":" << s.chord.bass_pitch_class
      << ",\"confidence\":";
  AppendNumber(out, s.chord.confidence, 3);
  out << ",\"pitch_classes\":";
  AppendIntArray(out, s.chord.pitch_classes);
  out << '}';

  out << ",\"tempo_bpm\":";
  AppendNumber(out, s.tempo_bpm, 2);
  out << ",\"key\":{\"name\":";
  AppendQuoted(out, s.key.Name());
  out << ",\"tonic_pitch_class\":" << s.key.tonic_pitch_class
      << ",\"is_minor\":" << (s.key.is_minor ? "true" : "false")
      << ",\"fifths\":" << s.key.fifths << ",\"correlation\":";
  AppendNumber(out, s.key.correlation, 3);
  out << '}';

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
  out << ",\"notes\":[";
  for (std::size_t i = 0; i < s.notation.notes.size(); ++i) {
    if (i > 0) out << ',';
    const auto& qn = s.notation.notes[i];
    out << "{\"midi_pitch\":" << qn.midi_pitch
        << ",\"start_tick\":" << qn.start_tick
        << ",\"duration_ticks\":" << qn.duration_ticks
        << ",\"velocity\":";
    AppendNumber(out, qn.velocity, 3);
    out << ",\"tie_start\":" << (qn.tie_start ? "true" : "false")
        << ",\"tie_stop\":" << (qn.tie_stop ? "true" : "false")
        << ",\"is_chord\":" << (qn.is_chord ? "true" : "false") << '}';
  }
  out << "],\"tab_notes\":[";
  for (std::size_t i = 0; i < s.notation.tab_notes.size(); ++i) {
    if (i > 0) out << ',';
    const auto& tn = s.notation.tab_notes[i];
    out << "{\"string_number\":" << tn.string_number
        << ",\"fret\":" << tn.fret
        << ",\"midi_pitch\":" << tn.midi_pitch
        << ",\"tick\":" << tn.tick
        << ",\"duration_ticks\":" << tn.duration_ticks
        << ",\"velocity\":";
    AppendNumber(out, tn.velocity, 3);
    out << '}';
  }
  out << "],\"scrolling_ascii_tab\":";
  AppendQuoted(out, s.notation.scrolling_ascii_tab);
  out << "}}";
  return out.str();
}

}  // namespace overtone::analysis

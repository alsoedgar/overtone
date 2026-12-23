#include "overtone/terminal_viz/renderer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>

namespace overtone::terminal_viz {
namespace {

constexpr const char* kReset = "\x1b[0m";
constexpr const char* kBold = "\x1b[1m";
constexpr const char* kDim = "\x1b[38;5;244m";
constexpr const char* kAmber = "\x1b[38;5;214m";
constexpr const char* kGreen = "\x1b[38;5;71m";
constexpr const char* kCopper = "\x1b[38;5;173m";
constexpr const char* kOxblood = "\x1b[38;5;167m";
constexpr const char* kIvory = "\x1b[38;5;252m";

constexpr std::array<const char*, 8> kUtf8Blocks = {
    "\xe2\x96\x81", "\xe2\x96\x82", "\xe2\x96\x83", "\xe2\x96\x84",
    "\xe2\x96\x85", "\xe2\x96\x86", "\xe2\x96\x87", "\xe2\x96\x88",
};
constexpr std::array<char, 8> kAsciiLevels = {
    '.', ':', '-', '=', '+', '*', '#', '@',
};

std::string Color(const RenderOptions& opts, const char* code) {
  return opts.use_ansi ? std::string(code) : std::string();
}

std::string FormatTime(double sec) {
  const int total_tenths =
      std::max(0, static_cast<int>(std::llround(sec * 10.0)));
  const int mins = total_tenths / 600;
  const int secs = (total_tenths / 10) % 60;
  const int tenths = total_tenths % 10;
  std::ostringstream oss;
  oss << std::setfill('0') << std::setw(2) << mins << ':' << std::setw(2)
      << secs << '.' << tenths;
  return oss.str();
}

std::string HorizontalBar(float ratio, int width, bool use_utf8,
                          char fill_ascii = '#') {
  const float r = std::clamp(ratio, 0.0f, 1.0f);
  const int filled = std::clamp(
      static_cast<int>(std::lround(r * static_cast<float>(width))), 0, width);
  std::string out;
  for (int i = 0; i < width; ++i) {
    if (i < filled) {
      out += use_utf8 ? "\xe2\x96\x88" : std::string(1, fill_ascii);
    } else {
      out += use_utf8 ? "\xe2\x96\x91" : "-";
    }
  }
  return out;
}

std::string CentsNeedle(double cents_error, int width) {
  const int half = std::max(2, width / 2);
  const int total = half * 2 + 1;
  const int pos = std::clamp(
      half + static_cast<int>(std::llround((cents_error / 50.0) * half)), 0,
      total - 1);
  std::string out(static_cast<std::size_t>(total), '-');
  out[static_cast<std::size_t>(half)] = '|';
  out[static_cast<std::size_t>(pos)] =
      (std::abs(cents_error) <= 10.0) ? '*' : 'o';
  return "[" + out + "]";
}

}  // namespace

std::string TruncateWithEllipsis(const std::string& text,
                                 std::size_t max_len) {
  if (text.size() <= max_len) return text;
  if (max_len <= 3) return text.substr(0, max_len);
  return text.substr(0, max_len - 3) + "...";
}

std::string FormatSignedCents(double cents) {
  const double rounded = std::round(cents * 10.0) / 10.0;
  const double clean = (std::abs(rounded) < 0.05) ? 0.0 : rounded;
  std::ostringstream oss;
  oss << (clean >= 0.0 ? "+" : "") << std::fixed << std::setprecision(1)
      << clean << 'c';
  return oss.str();
}

std::array<int, 3> RoundPercentagesTo100(float h, float p, float n) {
  const std::array<double, 3> raw = {
      std::max(0.0, static_cast<double>(h)) * 100.0,
      std::max(0.0, static_cast<double>(p)) * 100.0,
      std::max(0.0, static_cast<double>(n)) * 100.0};
  const double sum = raw[0] + raw[1] + raw[2];
  if (sum <= 1e-9) return {0, 0, 100};
  std::array<int, 3> out{};
  std::array<double, 3> frac{};
  int total = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    const double scaled = raw[i] * (100.0 / sum);
    out[i] = static_cast<int>(std::floor(scaled));
    frac[i] = scaled - static_cast<double>(out[i]);
    total += out[i];
  }
  while (total < 100) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < 3; ++i) {
      if (frac[i] > frac[best]) best = i;
    }
    ++out[best];
    frac[best] = -1.0;
    ++total;
  }
  return out;
}

std::string RepeatUtf8(const char* glyph, int count) {
  std::string out;
  for (int i = 0; i < count; ++i) out += glyph;
  return out;
}

std::string RenderSnapshotFrame(
    const overtone::analysis::AnalysisSnapshot& snap,
    const RenderOptions& options) {
  const int width = std::clamp(options.width_cols, 48, 160);
  const bool utf8 = options.use_utf8;
  const std::string rule(static_cast<std::size_t>(width), '-');
  const std::size_t max_title =
      static_cast<std::size_t>(std::max(8, width - 56));

  std::ostringstream out;
  out << Color(options, kBold) << Color(options, kAmber) << "OVERTONE"
      << Color(options, kReset) << ' ' << Color(options, kIvory)
      << TruncateWithEllipsis(snap.track_title, max_title)
      << Color(options, kReset) << "  "
      << FormatTime(snap.time_sec) << "/" << FormatTime(snap.total_duration_sec)
      << "  | " << std::fixed << std::setprecision(1) << snap.tempo_bpm
      << " BPM | Key: " << snap.key.Name() << " | Chord: "
      << Color(options, kBold) << Color(options, kGreen) << snap.chord.symbol
      << Color(options, kReset) << "\n";

  out << Color(options, kDim) << "DSP: " << snap.separator_name << " + "
      << snap.transcriber_name << " | A4=" << std::fixed << std::setprecision(1)
      << snap.reference_a4_hz << " Hz ("
      << FormatSignedCents(snap.tuning_cents_offset) << ")"
      << Color(options, kReset) << "\n";
  out << Color(options, kDim) << rule << Color(options, kReset) << "\n";

  // Level meter.
  const float db_norm = std::clamp((snap.db_fs + 60.0f) / 60.0f, 0.0f, 1.0f);
  const int meter_w = std::clamp(width - 28, 16, 48);
  const char* lvl_col =
      (snap.peak >= 0.98f) ? kOxblood : ((db_norm > 0.7f) ? kAmber : kGreen);
  out << "LVL " << Color(options, lvl_col)
      << HorizontalBar(db_norm, meter_w, utf8, '=') << Color(options, kReset)
      << ' ' << std::setw(6) << std::fixed << std::setprecision(1) << snap.db_fs
      << " dBFS  pk=" << std::setprecision(2) << snap.peak << "\n";

  // Stage 2: H/P/N breakdown and 4-stem energy decomposition.
  if (options.show_stems) {
    const int bar_w = std::clamp(width - 36, 18, 48);
    const int h_n = static_cast<int>(
        std::lround(snap.decomposition.harmonic_ratio * bar_w));
    const int p_n = static_cast<int>(
        std::lround(snap.decomposition.percussive_ratio * bar_w));
    const int n_n = std::max(0, bar_w - h_n - p_n);
    const auto hpn_pct = RoundPercentagesTo100(
        snap.decomposition.harmonic_ratio,
        snap.decomposition.percussive_ratio,
        snap.decomposition.noise_ratio);
    out << "SEP " << Color(options, kGreen)
        << (utf8 ? RepeatUtf8("\xe2\x96\x88", std::max(0, h_n))
                 : std::string(static_cast<std::size_t>(std::max(0, h_n)), 'H'))
        << Color(options, kCopper)
        << (utf8 ? RepeatUtf8("\xe2\x96\x93", std::max(0, p_n))
                 : std::string(static_cast<std::size_t>(std::max(0, p_n)), 'P'))
        << Color(options, kDim)
        << (utf8 ? RepeatUtf8("\xe2\x96\x91", n_n)
                 : std::string(static_cast<std::size_t>(n_n), 'N'))
        << Color(options, kReset) << "  H:" << std::setw(3) << hpn_pct[0]
        << "% P:" << std::setw(3) << hpn_pct[1]
        << "% N:" << std::setw(3) << hpn_pct[2]
        << "% flat=" << std::setprecision(2)
        << snap.decomposition.spectral_flatness << "\n";

    const int stem_w = std::clamp(width - 30, 12, 36);
    for (const auto& st : snap.decomposition.stems) {
      std::string label = st.name;
      for (char& ch : label) {
        if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
      }
      label.resize(std::min<std::size_t>(label.size(), 6));
      const char* scol =
          (st.name == "vocals")
              ? kAmber
              : ((st.name == "bass")
                     ? kCopper
                     : ((st.name == "drums") ? kOxblood : kGreen));
      out << "  " << std::left << std::setw(6) << label << std::right << ' '
          << Color(options, scol)
          << HorizontalBar(std::clamp((st.db_fs + 60.0f) / 60.0f, 0.0f, 1.0f),
                           stem_w, utf8, '#')
          << Color(options, kReset) << ' ' << std::setw(3)
          << static_cast<int>(std::lround(st.energy_ratio * 100.0f)) << "%  "
          << std::setw(6) << std::setprecision(1) << st.db_fs << " dB\n";
    }
  }

  // Log-frequency spectrum bars.
  if (options.show_spectrum && !snap.spectrum.fft_db.empty()) {
    out << Color(options, kDim) << rule << Color(options, kReset) << "\n";
    const int spec_w = std::clamp(
        width - 10, 24, static_cast<int>(snap.spectrum.fft_db.size()));
    std::string row_top;
    std::string row_bot;
    for (int i = 0; i < spec_w; ++i) {
      const std::size_t idx = std::min(
          snap.spectrum.fft_db.size() - 1,
          static_cast<std::size_t>(
              (static_cast<double>(i) * snap.spectrum.fft_db.size()) / spec_w));
      const float norm = std::clamp((snap.spectrum.fft_db[idx] + 72.0f) / 66.0f,
                                    0.0f, 1.0f);
      const float scaled = norm * 16.0f;
      const int top_lvl =
          std::clamp(static_cast<int>(std::floor(scaled - 8.0f)), 0, 8);
      const int bot_lvl =
          std::clamp(static_cast<int>(std::floor(scaled)), 0, 8);
      row_top +=
          (top_lvl > 0)
              ? (utf8
                     ? kUtf8Blocks[static_cast<std::size_t>(top_lvl - 1)]
                     : std::string(
                           1,
                           kAsciiLevels[static_cast<std::size_t>(top_lvl - 1)]))
              : " ";
      row_bot +=
          (bot_lvl > 0)
              ? (utf8
                     ? kUtf8Blocks[static_cast<std::size_t>(bot_lvl - 1)]
                     : std::string(
                           1,
                           kAsciiLevels[static_cast<std::size_t>(bot_lvl - 1)]))
              : (utf8 ? "\xe2\x96\x81" : ".");
    }
    out << "SPEC  " << Color(options, kAmber) << row_top
        << Color(options, kReset) << "\n";
    out << "40Hz  " << Color(options, kGreen) << row_bot
        << Color(options, kReset) << " 8k\n";
  }

  // Stage 3: Dominant frequencies in Hz with cents offset + active notes.
  if (options.show_frequencies) {
    out << Color(options, kDim) << rule << Color(options, kReset) << "\n";
    out << Color(options, kDim)
        << "FREQS  Hz         Note   Cents             Delta     dBFS"
        << Color(options, kReset) << "\n";
    const std::size_t max_rows =
        std::min<std::size_t>(5, snap.dominant_freqs.size());
    for (std::size_t i = 0; i < max_rows; ++i) {
      const auto& df = snap.dominant_freqs[i];
      out << "       " << std::setw(8) << std::fixed << std::setprecision(1)
          << df.freq_hz << "   " << std::left << std::setw(5) << df.note_name
          << std::right << ' ' << CentsNeedle(df.cents_error, 13) << ' '
          << std::setw(7) << FormatSignedCents(df.cents_error) << "  "
          << std::setw(6) << std::setprecision(1) << df.db_fs << "\n";
    }
    if (max_rows == 0) {
      out << "       (silence)\n";
    }

    out << "NOTES ";
    int shown = 0;
    for (const auto& an : snap.active_notes) {
      if (!an.is_active_now) continue;
      out << Color(options, kAmber) << an.note_name << Color(options, kReset)
          << '(' << std::fixed << std::setprecision(0) << an.freq_hz << "Hz) ";
      if (++shown >= 8) break;
    }
    if (shown == 0)
      out << Color(options, kDim) << "--" << Color(options, kReset);
    out << "\n";
  }

  // Stage 4: Optional scrolling guitar tab ribbon.
  if (options.show_tab && !snap.notation.scrolling_ascii_tab.empty()) {
    out << Color(options, kDim) << rule << Color(options, kReset) << "\n";
    out << snap.notation.scrolling_ascii_tab;
    if (snap.notation.scrolling_ascii_tab.back() != '\n') out << '\n';
  }

  return out.str();
}

}  // namespace overtone::terminal_viz

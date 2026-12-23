#ifndef OVT_CORE_TYPES_H_
#define OVT_CORE_TYPES_H_

#include <complex>
#include <cstddef>
#include <string>
#include <vector>

namespace overtone::core {

struct AudioBuffer {
  int sample_rate = 44100;
  int channels = 1;
  // Interleaved sample layout: [frame * channels + ch].
  std::vector<float> samples;

  std::size_t num_frames() const {
    if (channels <= 0) return 0;
    return samples.size() / static_cast<std::size_t>(channels);
  }

  double duration_sec() const {
    if (sample_rate <= 0) return 0.0;
    return static_cast<double>(num_frames()) / static_cast<double>(sample_rate);
  }

  bool empty() const { return samples.empty() || channels <= 0; }

  float at(std::size_t frame, int ch = 0) const {
    return samples[frame * static_cast<std::size_t>(channels) +
                   static_cast<std::size_t>(ch)];
  }

  float& at(std::size_t frame, int ch = 0) {
    return samples[frame * static_cast<std::size_t>(channels) +
                   static_cast<std::size_t>(ch)];
  }

  AudioBuffer ToMono() const;
  AudioBuffer Slice(double start_sec, double end_sec) const;
  AudioBuffer Channel(int ch) const;
  void Normalize(float target_peak = 0.99f);
  float PeakAbs() const;
  float Rms() const;
};

struct Spectrogram {
  int sample_rate = 44100;
  int fft_size = 2048;
  int hop_size = 512;
  int num_frames = 0;
  int num_bins = 0;  // fft_size / 2 + 1
  // Row-major layout: [frame * num_bins + bin].
  std::vector<std::complex<float>> data;

  std::complex<float> at(int frame, int bin) const {
    return data[static_cast<std::size_t>(frame) *
                    static_cast<std::size_t>(num_bins) +
                static_cast<std::size_t>(bin)];
  }

  std::complex<float>& at(int frame, int bin) {
    return data[static_cast<std::size_t>(frame) *
                    static_cast<std::size_t>(num_bins) +
                static_cast<std::size_t>(bin)];
  }

  float Mag(int frame, int bin) const { return std::abs(at(frame, bin)); }

  float Power(int frame, int bin) const {
    const auto c = at(frame, bin);
    return c.real() * c.real() + c.imag() * c.imag();
  }

  double BinToHz(int bin) const {
    if (fft_size <= 0) return 0.0;
    return static_cast<double>(bin) * static_cast<double>(sample_rate) /
           static_cast<double>(fft_size);
  }

  double FrameToSec(int frame) const {
    if (sample_rate <= 0) return 0.0;
    return static_cast<double>(frame) * static_cast<double>(hop_size) /
           static_cast<double>(sample_rate);
  }
};

struct StemSet {
  AudioBuffer vocals;
  AudioBuffer bass;
  AudioBuffer drums;
  AudioBuffer other;
  // Populated by 6-stem separators (e.g., htdemucs_6s); empty for 4-stem.
  AudioBuffer guitar;
  AudioBuffer piano;
};

struct PitchBendPoint {
  double time_sec = 0.0;
  double cents = 0.0;  // Relative to NoteEvent::midi_pitch.
};

struct NoteEvent {
  double start_sec = 0.0;
  double end_sec = 0.0;
  int midi_pitch = 60;
  float velocity = 0.8f;    // Normalized to [0, 1].
  float confidence = 1.0f;  // Normalized to [0, 1].
  std::string instrument = "other";
  std::vector<PitchBendPoint> pitch_bends;

  double duration_sec() const { return end_sec - start_sec; }
};

struct TimeSignature {
  int numerator = 4;
  int denominator = 4;
};

struct BeatGrid {
  double bpm = 120.0;
  TimeSignature time_signature{};
  std::vector<double> beats_sec;
  std::vector<double> downbeats_sec;
};

struct KeySignature {
  int tonic_pitch_class = 0;  // 0=C .. 11=B.
  bool is_minor = false;
  int fifths = 0;             // MusicXML fifths in [-7, 7].
  double correlation = 0.0;   // Krumhansl-Schmuckler Pearson r.

  std::string Name() const;
};

struct TabNote {
  // MusicXML 4.0 convention: 1 = highest-pitched string, N = lowest-pitched.
  int string_number = 1;
  int fret = 0;
  int midi_pitch = 60;
  int tick = 0;
  int duration_ticks = 0;
  float velocity = 0.8f;
};

double HzToMidi(double hz);
double MidiToHz(double midi);
int MidiToPitchClass(int midi);
int MidiToOctave(int midi);
std::string PitchClassName(int pitch_class, bool use_flats = false);
std::string MidiToNoteName(int midi, bool use_flats = false);

class Separator {
 public:
  virtual ~Separator() = default;
  virtual std::string Name() const = 0;
  virtual StemSet Separate(const AudioBuffer& mix) const = 0;
};

class Transcriber {
 public:
  virtual ~Transcriber() = default;
  virtual std::string Name() const = 0;
  virtual std::vector<NoteEvent> Transcribe(
      const AudioBuffer& audio,
      const std::string& instrument = "other") const = 0;
};

}  // namespace overtone::core

#endif  // OVT_CORE_TYPES_H_

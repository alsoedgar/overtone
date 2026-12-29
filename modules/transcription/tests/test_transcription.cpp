#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "overtone/core/onnx_ep.h"
#include "overtone/core/synth.h"
#include "overtone/test/check.h"
#include "overtone/transcription/basic_pitch_decoder.h"
#include "overtone/transcription/midi_writer.h"
#include "overtone/transcription/onset_detector.h"
#include "overtone/transcription/polyphonic_transcriber.h"
#include "overtone/transcription/yin_tracker.h"

namespace {

using overtone::core::AudioBuffer;
using overtone::core::NoteEvent;
using overtone::core::PitchBendPoint;
using overtone::core::SynthNoteSpec;
using overtone::core::SynthNotes;
using overtone::transcription::BasicPitchConfig;
using overtone::transcription::BasicPitchOutputs;
using overtone::transcription::DecodeBasicPitchOutputs;
using overtone::transcription::DetectOnsets;
using overtone::transcription::EstimateYinPitch;
using overtone::transcription::MidiWriteOptions;
using overtone::transcription::OnnxBasicPitchTranscriber;
using overtone::transcription::PolyphonicTranscriber;
using overtone::transcription::RenderMidiBytes;
using overtone::transcription::WriteMidiFile;
using overtone::transcription::YinTranscriber;

AudioBuffer SynthHarmonicTone(double freq_hz, double duration_sec,
                              int sample_rate = 44100, int num_harmonics = 4,
                              float amplitude = 0.5f) {
  AudioBuffer buf;
  buf.sample_rate = sample_rate;
  buf.channels = 1;
  const std::size_t n = static_cast<std::size_t>(
      std::llround(duration_sec * static_cast<double>(sample_rate)));
  buf.samples.assign(n, 0.0f);

  const double two_pi = 2.0 * std::numbers::pi_v<double>;
  const double nyquist = 0.48 * static_cast<double>(sample_rate);
  double wsum = 0.0;
  for (int h = 1; h <= num_harmonics; ++h) {
    if (freq_hz * h < nyquist) wsum += 1.0 / static_cast<double>(h);
  }
  for (std::size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / static_cast<double>(sample_rate);
    double v = 0.0;
    for (int h = 1; h <= num_harmonics; ++h) {
      const double fh = freq_hz * static_cast<double>(h);
      if (fh >= nyquist) break;
      v += (1.0 / static_cast<double>(h)) * std::sin(two_pi * fh * t);
    }
    buf.samples[i] = static_cast<float>((v / wsum) * amplitude);
  }
  return buf;
}

double MedianCentsError(
    const std::vector<overtone::transcription::PitchFrame>& frames,
    double target_hz) {
  std::vector<double> errors;
  for (const auto& f : frames) {
    if (f.voiced && f.freq_hz > 0.0) {
      errors.push_back(std::abs(1200.0 * std::log2(f.freq_hz / target_hz)));
    }
  }
  OVT_EXPECT_TRUE(!errors.empty());
  std::sort(errors.begin(), errors.end());
  return errors[errors.size() / 2];
}

uint16_t ReadUint16Be(const std::vector<uint8_t>& b, std::size_t off) {
  return static_cast<uint16_t>((static_cast<uint16_t>(b[off]) << 8) |
                               static_cast<uint16_t>(b[off + 1]));
}

uint32_t ReadUint32Be(const std::vector<uint8_t>& b, std::size_t off) {
  return (static_cast<uint32_t>(b[off]) << 24) |
         (static_cast<uint32_t>(b[off + 1]) << 16) |
         (static_cast<uint32_t>(b[off + 2]) << 8) |
         static_cast<uint32_t>(b[off + 3]);
}

uint32_t ReadVlq(const std::vector<uint8_t>& b, std::size_t& off) {
  uint32_t val = 0;
  for (int i = 0; i < 4; ++i) {
    const uint8_t byte = b[off++];
    val = (val << 7) | (byte & 0x7Fu);
    if ((byte & 0x80u) == 0) break;
  }
  return val;
}

}  // namespace

OVT_TEST(OnsetDetectorRecoversFourAttacks) {
  const std::vector<double> expected = {0.25, 0.75, 1.25, 1.75};
  const std::vector<SynthNoteSpec> specs = {
      {0.25, 0.55, 60, 0.6f, 4},
      {0.75, 1.05, 64, 0.6f, 4},
      {1.25, 1.55, 67, 0.6f, 4},
      {1.75, 2.05, 72, 0.6f, 4},
  };
  const AudioBuffer audio = SynthNotes(specs, 44100, 2.3);
  const std::vector<double> onsets = DetectOnsets(audio);

  OVT_EXPECT_EQ(onsets.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    OVT_EXPECT_NEAR(onsets[i], expected[i], 0.05);
  }

  AudioBuffer silence;
  silence.sample_rate = 44100;
  silence.channels = 1;
  silence.samples.assign(44100, 0.0f);
  OVT_EXPECT_TRUE(DetectOnsets(silence).empty());
}

OVT_TEST(YinTracksHarmonicRichTonesWithinFiveCents) {
  const std::vector<double> freqs = {110.0, 220.0, 440.0, 659.25};
  for (double freq : freqs) {
    const AudioBuffer tone = SynthHarmonicTone(freq, 0.6, 44100, 4, 0.5f);
    const auto frames = EstimateYinPitch(tone);
    OVT_EXPECT_TRUE(!frames.empty());
    const double cents_err = MedianCentsError(frames, freq);
    OVT_EXPECT_TRUE(cents_err < 5.0);
  }
}

OVT_TEST(YinTranscriberRecoversFourNoteMelody) {
  const std::vector<SynthNoteSpec> specs = {
      {0.05, 0.45, 60, 0.5f, 4},  // C4
      {0.45, 0.85, 64, 0.5f, 4},  // E4
      {0.85, 1.25, 67, 0.5f, 4},  // G4
      {1.25, 1.65, 69, 0.5f, 4},  // A4
  };
  const AudioBuffer melody = SynthNotes(specs, 44100, 1.8);
  const YinTranscriber transcriber;
  const std::vector<NoteEvent> notes = transcriber.Transcribe(melody, "vocals");

  OVT_EXPECT_EQ(notes.size(), specs.size());
  for (std::size_t i = 0; i < specs.size(); ++i) {
    OVT_EXPECT_EQ(notes[i].midi_pitch, specs[i].midi_pitch);
    OVT_EXPECT_NEAR(notes[i].start_sec, specs[i].start_sec, 0.03);
    OVT_EXPECT_NEAR(notes[i].duration_sec(),
                    specs[i].end_sec - specs[i].start_sec, 0.06);
    OVT_EXPECT_EQ(notes[i].instrument, std::string("vocals"));
  }

  // Microtonal tone (+35 cents above A4 = 440 Hz) produces pitch bends.
  const double sharp_a4 = 440.0 * std::pow(2.0, 35.0 / 1200.0);
  const AudioBuffer bent = SynthHarmonicTone(sharp_a4, 0.4, 44100, 4, 0.5f);
  const auto bent_notes = transcriber.Transcribe(bent, "vocals");
  OVT_EXPECT_EQ(bent_notes.size(), static_cast<std::size_t>(1));
  OVT_EXPECT_EQ(bent_notes[0].midi_pitch, 69);
  OVT_EXPECT_TRUE(!bent_notes[0].pitch_bends.empty());
  OVT_EXPECT_NEAR(
      bent_notes[0].pitch_bends[bent_notes[0].pitch_bends.size() / 2].cents,
      35.0, 5.0);
}

OVT_TEST(PolyphonicTranscriberDetectsTriads) {
  const PolyphonicTranscriber transcriber;

  const std::vector<SynthNoteSpec> c_major_specs = {
      {0.1, 1.1, 60, 0.3f, 4},
      {0.1, 1.1, 64, 0.3f, 4},
      {0.1, 1.1, 67, 0.3f, 4},
  };
  const AudioBuffer c_major = SynthNotes(c_major_specs, 44100, 1.2);
  const auto c_notes = transcriber.Transcribe(c_major, "other");
  std::set<int> c_pitches;
  for (const auto& n : c_notes) c_pitches.insert(n.midi_pitch);
  const std::set<int> expected_c = {60, 64, 67};
  OVT_EXPECT_EQ(c_pitches.size(), expected_c.size());
  OVT_EXPECT_TRUE(c_pitches == expected_c);
  for (const auto& note : c_notes) {
    OVT_EXPECT_NEAR(note.start_sec, 0.1, 0.04);
  }

  const std::vector<SynthNoteSpec> a_minor_specs = {
      {0.1, 1.1, 57, 0.3f, 4},
      {0.1, 1.1, 60, 0.3f, 4},
      {0.1, 1.1, 64, 0.3f, 4},
  };
  const AudioBuffer a_minor = SynthNotes(a_minor_specs, 44100, 1.2);
  const auto a_notes = transcriber.Transcribe(a_minor, "other");
  std::set<int> a_pitches;
  for (const auto& n : a_notes) a_pitches.insert(n.midi_pitch);
  const std::set<int> expected_a = {57, 60, 64};
  OVT_EXPECT_EQ(a_pitches.size(), expected_a.size());
  OVT_EXPECT_TRUE(a_pitches == expected_a);
}

OVT_TEST(BasicPitchKeepsStrongestSupportedAttackAndLaterRepetition) {
  BasicPitchConfig cfg;
  cfg.frame_rate_hz = 100.0;
  cfg.min_note_sec = 0.05;
  cfg.num_pitches = 1;
  cfg.onset_threshold = 0.5f;
  BasicPitchOutputs out;
  out.num_frames = 30;
  out.onset.assign(30, 0.0f);
  out.note.assign(30, 0.8f);
  out.note[0] = out.note[1] = 0.0f;
  out.onset[0] = 0.95f;  // No frame support.
  out.onset[2] = 0.9f;
  out.onset[5] = 0.6f;   // Trailing shoulder.
  out.onset[15] = 0.7f;  // Leading shoulder of the repetition.
  out.onset[18] = 0.8f;
  const auto notes = DecodeBasicPitchOutputs(out, cfg, "piano");
  OVT_EXPECT_EQ(notes.size(), std::size_t{2});
  OVT_EXPECT_NEAR(notes[0].start_sec, 0.02, 1e-6);
  OVT_EXPECT_NEAR(notes[0].end_sec, 0.18, 1e-6);
  OVT_EXPECT_NEAR(notes[1].start_sec, 0.18, 1e-6);
}

OVT_TEST(BasicPitchDecoderParsesSyntheticTensors) {
  BasicPitchConfig cfg;
  const int num_frames = 40;
  const int num_pitches = cfg.num_pitches;
  const int contour_cols = num_pitches * cfg.contour_bins_per_semitone;

  BasicPitchOutputs out;
  out.num_frames = num_frames;
  out.note.assign(static_cast<std::size_t>(num_frames * num_pitches), 0.0f);
  out.onset.assign(static_cast<std::size_t>(num_frames * num_pitches), 0.0f);
  out.contour.assign(static_cast<std::size_t>(num_frames * contour_cols), 0.0f);

  // Note 1: MIDI 60 (index 39), frames [5, 20), bent +33.3 cents (bin 3*p + 2).
  const int p1 = 60 - cfg.midi_offset;
  out.onset[static_cast<std::size_t>(5 * num_pitches + p1)] = 0.9f;
  for (int t = 5; t < 20; ++t) {
    out.note[static_cast<std::size_t>(t * num_pitches + p1)] = 0.8f;
    out.contour[static_cast<std::size_t>(t * contour_cols + 3 * p1 + 2)] = 1.0f;
  }

  // Note 2: MIDI 64 (index 43), frames [15, 30), flat (bin 3*p + 1).
  const int p2 = 64 - cfg.midi_offset;
  out.onset[static_cast<std::size_t>(15 * num_pitches + p2)] = 0.85f;
  for (int t = 15; t < 30; ++t) {
    out.note[static_cast<std::size_t>(t * num_pitches + p2)] = 0.75f;
    out.contour[static_cast<std::size_t>(t * contour_cols + 3 * p2 + 1)] = 1.0f;
  }

  const auto notes = DecodeBasicPitchOutputs(out, cfg, "other");
  OVT_EXPECT_EQ(notes.size(), static_cast<std::size_t>(2));

  OVT_EXPECT_EQ(notes[0].midi_pitch, 60);
  OVT_EXPECT_NEAR(notes[0].start_sec, 5.0 / cfg.frame_rate_hz, 1e-6);
  OVT_EXPECT_NEAR(notes[0].end_sec, 20.0 / cfg.frame_rate_hz, 1e-6);
  OVT_EXPECT_TRUE(!notes[0].pitch_bends.empty());
  OVT_EXPECT_NEAR(notes[0].pitch_bends.front().cents, 100.0 / 3.0, 0.2);

  OVT_EXPECT_EQ(notes[1].midi_pitch, 64);
  OVT_EXPECT_NEAR(notes[1].start_sec, 15.0 / cfg.frame_rate_hz, 1e-6);
  OVT_EXPECT_NEAR(notes[1].end_sec, 30.0 / cfg.frame_rate_hz, 1e-6);
  OVT_EXPECT_TRUE(notes[1].pitch_bends.empty());
  const OnnxBasicPitchTranscriber unloaded("nonexistent.onnx", cfg);
  OVT_EXPECT_TRUE(unloaded.ActiveProvider() == "none");

  OVT_EXPECT_EQ(unloaded.FallbackProvider(), "none");
  bool threw = false;
  try {
    AudioBuffer buf;
    buf.sample_rate = 22050;
    buf.samples.assign(2205, 0.0f);
    (void)unloaded.Transcribe(buf);
  } catch (const overtone::core::OnnxModelError& error) {
    threw = !error.is_separator();
  }
  OVT_EXPECT_TRUE(threw);
  OVT_EXPECT_EQ(unloaded.ActiveProvider(), "none");
}

OVT_TEST(MidiWriterProducesValidSmfFormat0) {
  const std::string path = "test_stage3_output.mid";
  std::vector<NoteEvent> notes;
  NoteEvent n1{0.0, 0.5, 60, 0.8f, 1.0f, "other", {PitchBendPoint{0.25, 50.0}}};
  NoteEvent n2{0.5, 1.0, 64, 0.7f, 1.0f, "other", {}};
  NoteEvent n3{0.5, 1.0, 67, 0.75f, 1.0f, "other", {}};
  notes.push_back(n1);
  notes.push_back(n2);
  notes.push_back(n3);

  MidiWriteOptions opts;
  opts.bpm = 120.0;
  opts.ticks_per_quarter = 480;
  WriteMidiFile(path, notes, opts);

  std::ifstream in(path, std::ios::binary);
  OVT_EXPECT_TRUE(in.is_open());
  const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
  in.close();
  std::remove(path.c_str());

  OVT_EXPECT_TRUE(bytes.size() > 22);
  OVT_EXPECT_EQ(std::string(bytes.begin(), bytes.begin() + 4),
                std::string("MThd"));
  OVT_EXPECT_EQ(ReadUint32Be(bytes, 4), static_cast<uint32_t>(6));
  OVT_EXPECT_EQ(ReadUint16Be(bytes, 8), static_cast<uint16_t>(0));
  OVT_EXPECT_EQ(ReadUint16Be(bytes, 10), static_cast<uint16_t>(1));
  OVT_EXPECT_EQ(ReadUint16Be(bytes, 12), static_cast<uint16_t>(480));

  OVT_EXPECT_EQ(std::string(bytes.begin() + 14, bytes.begin() + 18),
                std::string("MTrk"));
  const uint32_t track_len = ReadUint32Be(bytes, 18);
  OVT_EXPECT_EQ(static_cast<std::size_t>(track_len), bytes.size() - 22);

  // Verify end-of-track meta-event FF 2F 00.
  OVT_EXPECT_EQ(bytes[bytes.size() - 3], static_cast<uint8_t>(0xFF));
  OVT_EXPECT_EQ(bytes[bytes.size() - 2], static_cast<uint8_t>(0x2F));
  OVT_EXPECT_EQ(bytes[bytes.size() - 1], static_cast<uint8_t>(0x00));

  std::size_t pos = 22;
  bool found_tempo = false;
  int note_on_count = 0;
  int note_off_count = 0;
  int pitch_bend_count = 0;
  bool found_eot = false;

  while (pos < bytes.size()) {
    (void)ReadVlq(bytes, pos);
    const uint8_t status = bytes[pos++];
    if (status == 0xFF) {
      const uint8_t meta_type = bytes[pos++];
      const uint32_t len = ReadVlq(bytes, pos);
      if (meta_type == 0x51 && len == 3) {
        const uint32_t us_per_q = (static_cast<uint32_t>(bytes[pos]) << 16) |
                                  (static_cast<uint32_t>(bytes[pos + 1]) << 8) |
                                  static_cast<uint32_t>(bytes[pos + 2]);
        OVT_EXPECT_EQ(us_per_q, static_cast<uint32_t>(500000));
        found_tempo = true;
      } else if (meta_type == 0x2F && len == 0) {
        found_eot = true;
      }
      pos += len;
    } else if ((status & 0xF0) == 0xC0 || (status & 0xF0) == 0xD0) {
      ++pos;
    } else {
      if ((status & 0xF0) == 0x90) ++note_on_count;
      if ((status & 0xF0) == 0x80) ++note_off_count;
      if ((status & 0xF0) == 0xE0) ++pitch_bend_count;
      pos += 2;
    }
  }

  OVT_EXPECT_TRUE(found_tempo);
  OVT_EXPECT_TRUE(found_eot);
  OVT_EXPECT_EQ(note_on_count, 3);
  OVT_EXPECT_EQ(note_off_count, 3);
  OVT_EXPECT_TRUE(pitch_bend_count >= 1);
}

OVT_TEST(RenderMidiBytesValidatesAndHardensInputs) {
  auto count_note_events = [](const std::vector<uint8_t>& bytes, int* note_ons,
                              int* note_offs, int* bends) {
    *note_ons = 0;
    *note_offs = 0;
    *bends = 0;
    OVT_EXPECT_TRUE(bytes.size() > 22);
    OVT_EXPECT_EQ(std::string(bytes.begin(), bytes.begin() + 4),
                  std::string("MThd"));
    OVT_EXPECT_EQ(std::string(bytes.begin() + 14, bytes.begin() + 18),
                  std::string("MTrk"));
    const uint32_t track_len = ReadUint32Be(bytes, 18);
    OVT_EXPECT_EQ(static_cast<std::size_t>(track_len), bytes.size() - 22);
    OVT_EXPECT_EQ(bytes[bytes.size() - 3], static_cast<uint8_t>(0xFF));
    OVT_EXPECT_EQ(bytes[bytes.size() - 2], static_cast<uint8_t>(0x2F));
    OVT_EXPECT_EQ(bytes[bytes.size() - 1], static_cast<uint8_t>(0x00));

    std::size_t pos = 22;
    while (pos < bytes.size()) {
      (void)ReadVlq(bytes, pos);
      const uint8_t status = bytes[pos++];
      if (status == 0xFF) {
        (void)bytes[pos++];
        const uint32_t len = ReadVlq(bytes, pos);
        pos += len;
      } else if ((status & 0xF0) == 0xC0 || (status & 0xF0) == 0xD0) {
        ++pos;
      } else {
        if ((status & 0xF0) == 0x90) ++(*note_ons);
        if ((status & 0xF0) == 0x80) ++(*note_offs);
        if ((status & 0xF0) == 0xE0) ++(*bends);
        pos += 2;
      }
    }
    OVT_EXPECT_EQ(pos, bytes.size());
  };

  int note_ons = 0;
  int note_offs = 0;
  int bends = 0;
  const auto empty_bytes = RenderMidiBytes({});
  count_note_events(empty_bytes, &note_ons, &note_offs, &bends);
  OVT_EXPECT_EQ(note_ons, 0);
  OVT_EXPECT_EQ(note_offs, 0);
  OVT_EXPECT_EQ(bends, 0);

  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<NoteEvent> notes = {
      {nan, 0.5, 60, 0.8f, 1.0f, "other", {}},
      {0.0, inf, 62, 0.8f, 1.0f, "other", {}},
      {1e12, 1e12 + 1.0, 65, 0.8f, 1.0f, "other", {}},
      {0.1,
       0.6,
       64,
       0.8f,
       1.0f,
       "other",
       {PitchBendPoint{nan, 25.0}, PitchBendPoint{0.3, inf}}},
      {0.2,
       1e12,
       67,
       std::numeric_limits<float>::quiet_NaN(),
       1.0f,
       "other",
       {}},
  };
  const auto hardened = RenderMidiBytes(notes);
  count_note_events(hardened, &note_ons, &note_offs, &bends);
  OVT_EXPECT_EQ(note_ons, 2);
  OVT_EXPECT_EQ(note_offs, 2);
  OVT_EXPECT_EQ(bends, 0);

  for (double bad_bpm : {nan, inf, -inf, 0.0, -120.0}) {
    MidiWriteOptions opts;
    opts.bpm = bad_bpm;
    bool threw = false;
    try {
      (void)RenderMidiBytes({}, opts);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    OVT_EXPECT_TRUE(threw);
  }
}

OVT_TEST(BassYinConfigDetectsLowE1AndA1) {
  const auto cfg = overtone::transcription::MakeBassYinConfig();
  const YinTranscriber bass_yin(cfg);

  // E1 (MIDI 28, ~41.20 Hz) and A1 (MIDI 33, 55.0 Hz) at 44.1 kHz.
  const std::vector<SynthNoteSpec> specs = {
      {0.05, 0.75, 28, 0.6f, 4},
      {0.80, 1.50, 33, 0.6f, 4},
  };
  const AudioBuffer bass = SynthNotes(specs, 44100, 1.6);
  const auto notes = bass_yin.Transcribe(bass, "bass");
  OVT_EXPECT_EQ(notes.size(), std::size_t{2});
  OVT_EXPECT_EQ(notes[0].midi_pitch, 28);
  OVT_EXPECT_EQ(notes[1].midi_pitch, 33);
}

OVT_TEST(PolyphonicCmaj7AndSustainedChordNotSplitByUpperVoice) {
  const PolyphonicTranscriber transcriber;

  // Sustained Cmaj7 voicing with octave (C3, G3, B3, E4, C5) plus an upper
  // melody re-attack (G5) midway through the sustain.
  const std::vector<SynthNoteSpec> specs = {
      {0.10, 1.60, 48, 0.35f, 3},  // C3
      {0.10, 1.60, 55, 0.30f, 3},  // G3 (5th)
      {0.10, 1.60, 59, 0.30f, 3},  // B3 (maj7)
      {0.10, 1.60, 64, 0.30f, 3},  // E4 (3rd)
      {0.10, 1.60, 72, 0.28f, 3},  // C5 (octave)
      {0.75, 1.25, 79, 0.35f, 3},  // G5 upper re-attack
  };
  const AudioBuffer audio = SynthNotes(specs, 44100, 1.8);
  const auto notes = transcriber.Transcribe(audio, "piano");

  std::set<int> pitches;
  int sustained_c3_count = 0;
  for (const auto& n : notes) {
    pitches.insert(n.midi_pitch);
    if (n.midi_pitch == 48) {
      ++sustained_c3_count;
      OVT_EXPECT_TRUE(n.duration_sec() >= 1.1);
    }
  }
  OVT_EXPECT_TRUE(pitches.count(48) == 1);
  OVT_EXPECT_TRUE(pitches.count(55) == 1);
  OVT_EXPECT_TRUE(pitches.count(59) == 1);
  OVT_EXPECT_TRUE(pitches.count(64) == 1);
  OVT_EXPECT_TRUE(pitches.count(72) == 1);
  OVT_EXPECT_EQ(sustained_c3_count, 1);
}

OVT_TEST(BasicPitchBendStitchingAcrossOverlapPreservesAnchorAndBends) {
  BasicPitchConfig cfg;
  cfg.frame_rate_hz = 100.0;
  cfg.min_note_sec = 0.05;
  cfg.onset_threshold = 0.5f;
  cfg.frame_threshold = 0.3f;
  cfg.num_pitches = 24;
  cfg.midi_offset = 60;
  cfg.contour_bins_per_semitone = 3;
  cfg.min_contour_prob = 0.1f;

  const int num_frames = 140;
  const int p_count = cfg.num_pitches;
  const int c_cols = p_count * cfg.contour_bins_per_semitone;
  BasicPitchOutputs out;
  out.num_frames = num_frames;
  out.note.assign(static_cast<std::size_t>(num_frames * p_count), 0.0f);
  out.onset.assign(static_cast<std::size_t>(num_frames * p_count), 0.0f);
  out.contour.assign(static_cast<std::size_t>(num_frames * c_cols), 0.0f);

  // Note A: MIDI 60 (p=0), [0.00, 1.00], strong velocity, contour bends +33.3c
  // only in frames [40, 60) so there is no initial 0.0 anchor at t=0.00.
  out.onset[static_cast<std::size_t>(0 * p_count + 0)] = 0.9f;
  for (int t = 0; t < 100; ++t) {
    out.note[static_cast<std::size_t>(t * p_count + 0)] = 0.8f;
    const int bin = (t >= 40 && t < 60) ? 2 : 1;
    out.contour[static_cast<std::size_t>(t * c_cols + bin)] = 0.9f;
  }
  // Clear contour before frame 40 to force inserting a 0.0 anchor at t=0.00.
  for (int t = 0; t < 40; ++t) {
    out.contour[static_cast<std::size_t>(t * c_cols + 1)] = 0.0f;
  }

  // Note B: MIDI 72 (p=12), shorter overlapping note [0.05, 0.15].
  out.onset[static_cast<std::size_t>(5 * p_count + 12)] = 0.9f;
  for (int t = 5; t < 15; ++t) {
    out.note[static_cast<std::size_t>(t * p_count + 12)] = 0.85f;
  }

  // Note C: MIDI 61 (p=1), [1.01, 1.31], weak onset bent +33.3c above MIDI 61
  // (should stitch onto A across B with shifted bends around +133.3c).
  out.onset[static_cast<std::size_t>(101 * p_count + 1)] = 0.55f;
  for (int t = 101; t < 131; ++t) {
    out.note[static_cast<std::size_t>(t * p_count + 1)] = 0.5f;
    out.contour[static_cast<std::size_t>(t * c_cols + 3 * 1 + 2)] = 0.9f;
  }

  const auto notes = DecodeBasicPitchOutputs(out, cfg, "guitar");
  OVT_EXPECT_EQ(notes.size(), std::size_t{2});
  OVT_EXPECT_EQ(notes[0].midi_pitch, 60);
  OVT_EXPECT_NEAR(notes[0].start_sec, 0.0, 1e-6);
  OVT_EXPECT_NEAR(notes[0].end_sec, 1.31, 1e-6);
  // Confidence is duration-weighted: (0.8 * 1.0 + 0.5 * 0.3) / 1.3.
  OVT_EXPECT_NEAR(notes[0].confidence, (0.8 * 1.0 + 0.5 * 0.3) / 1.3, 1e-4);
  OVT_EXPECT_TRUE(!notes[0].pitch_bends.empty());
  OVT_EXPECT_NEAR(notes[0].pitch_bends.front().time_sec, 0.0, 1e-6);
  OVT_EXPECT_NEAR(notes[0].pitch_bends.front().cents, 0.0, 1e-6);

  bool saw_a_bend = false;
  bool saw_c_shifted_bend = false;
  for (const auto& pb : notes[0].pitch_bends) {
    if (pb.time_sec >= 0.45 && pb.time_sec <= 0.55 &&
        std::abs(pb.cents - 100.0 / 3.0) < 1.0) {
      saw_a_bend = true;
    }
    if (pb.time_sec >= 1.05 && pb.time_sec <= 1.25 &&
        std::abs(pb.cents - (100.0 + 100.0 / 3.0)) < 1.0) {
      saw_c_shifted_bend = true;
    }
  }
  OVT_EXPECT_TRUE(saw_a_bend);
  OVT_EXPECT_TRUE(saw_c_shifted_bend);
  OVT_EXPECT_EQ(notes[1].midi_pitch, 72);

  // A quiet sustain with a distinct new attack is a separate note.
  out.onset[static_cast<std::size_t>(101 * p_count + 1)] = 0.8f;
  const auto picked = DecodeBasicPitchOutputs(out, cfg, "guitar");
  OVT_EXPECT_EQ(picked.size(), std::size_t{3});
  OVT_EXPECT_EQ(picked[2].midi_pitch, 61);
  OVT_EXPECT_NEAR(picked[2].start_sec, 1.01, 1e-6);
}

OVT_TEST(BasicPitchContourInterpolationAndNoiseFloor) {
  BasicPitchConfig cfg;
  cfg.frame_rate_hz = 100.0;
  cfg.min_note_sec = 0.05;
  cfg.num_pitches = 4;
  cfg.midi_offset = 60;
  cfg.contour_bins_per_semitone = 3;
  cfg.min_contour_prob = 0.1f;

  const int num_frames = 20;
  const int p_count = cfg.num_pitches;
  const int c_cols = p_count * cfg.contour_bins_per_semitone;
  BasicPitchOutputs out;
  out.num_frames = num_frames;
  out.note.assign(static_cast<std::size_t>(num_frames * p_count), 0.0f);
  out.onset.assign(static_cast<std::size_t>(num_frames * p_count), 0.0f);
  out.contour.assign(static_cast<std::size_t>(num_frames * c_cols), 0.0f);

  // Note 0: probability-weighted centroid (0.6 at 0c, 0.4 at +33.3c => +13.3c).
  out.onset[0] = 0.9f;
  for (int t = 0; t < 15; ++t) {
    out.note[static_cast<std::size_t>(t * p_count)] = 0.8f;
    out.contour[static_cast<std::size_t>(t * c_cols + 1)] = 0.6f;
    out.contour[static_cast<std::size_t>(t * c_cols + 2)] = 0.4f;
  }

  // Note 1: contour below min_contour_prob noise floor yields no pitch bends.
  out.onset[2] = 0.9f;
  for (int t = 0; t < 15; ++t) {
    out.note[static_cast<std::size_t>(t * p_count + 2)] = 0.8f;
    out.contour[static_cast<std::size_t>(t * c_cols + 3 * 2 + 2)] = 0.05f;
  }

  const auto notes = DecodeBasicPitchOutputs(out, cfg, "guitar");
  OVT_EXPECT_EQ(notes.size(), std::size_t{2});
  OVT_EXPECT_TRUE(!notes[0].pitch_bends.empty());
  OVT_EXPECT_NEAR(notes[0].pitch_bends[5].cents, 40.0 / 3.0, 0.5);
  OVT_EXPECT_TRUE(notes[1].pitch_bends.empty());

  // Verify contour_bins_per_semitone = 1 does not bleed across semitones.
  cfg.contour_bins_per_semitone = 1;
  out.contour.assign(static_cast<std::size_t>(num_frames * p_count), 0.0f);
  for (int t = 0; t < 15; ++t) {
    out.contour[static_cast<std::size_t>(t * p_count + 0)] = 0.2f;
    out.contour[static_cast<std::size_t>(t * p_count + 1)] = 0.9f;
  }
  const auto notes_b1 = DecodeBasicPitchOutputs(out, cfg, "guitar");
  OVT_EXPECT_TRUE(!notes_b1.empty());
  OVT_EXPECT_TRUE(notes_b1[0].pitch_bends.empty());
}

OVT_TEST(BasicPitchGhostFilterUsesConfigThresholds) {
  BasicPitchConfig cfg;
  cfg.frame_rate_hz = 100.0;
  cfg.min_note_sec = 0.05;
  cfg.num_pitches = 24;
  cfg.midi_offset = 60;
  cfg.include_pitch_bends = false;

  const int num_frames = 20;
  const int p_count = cfg.num_pitches;
  BasicPitchOutputs out;
  out.num_frames = num_frames;
  out.note.assign(static_cast<std::size_t>(num_frames * p_count), 0.0f);
  out.onset.assign(static_cast<std::size_t>(num_frames * p_count), 0.0f);

  // Strong fundamental MIDI 60 (vel ~0.95) and weak +12 ghost MIDI 72 (~0.25).
  out.onset[0] = 0.95f;
  out.onset[12] = 0.5f;
  for (int t = 0; t < 15; ++t) {
    out.note[static_cast<std::size_t>(t * p_count + 0)] = 0.95f;
    out.note[static_cast<std::size_t>(t * p_count + 12)] = 0.30f;
  }

  // Note vel(72) = 0.40, vel(60) = 0.95 -> ratio = 0.42.
  cfg.ghost_velocity_ratio = 0.50f;
  cfg.ghost_window_sec = 0.04;
  OVT_EXPECT_EQ(DecodeBasicPitchOutputs(out, cfg, "guitar").size(),
                std::size_t{1});

  cfg.ghost_velocity_ratio = 0.32f;
  OVT_EXPECT_EQ(DecodeBasicPitchOutputs(out, cfg, "guitar").size(),
                std::size_t{2});
}

OVT_TEST(YinRealFftTracksBassE1WithinFiveCents) {
  const auto cfg = overtone::transcription::MakeBassYinConfig();
  for (double freq : {41.2034, 55.0, 97.9989}) {
    const AudioBuffer tone = SynthHarmonicTone(freq, 0.8, 44100, 4, 0.5f);
    const auto frames = EstimateYinPitch(tone, cfg.yin);
    OVT_EXPECT_TRUE(!frames.empty());
    const double cents_err = MedianCentsError(frames, freq);
    OVT_EXPECT_TRUE(cents_err < 5.0);
  }
}

OVT_MAIN()

# `ovt_notation` — Beat Tracking, Key Estimation, Quantization, Tablature & MusicXML 4.0

Pure C++20 notation pipeline converting transcribed `overtone::core::NoteEvent` lists and audio buffers into beat grids, musical keys, quantized measures, playable string/fret tablature, MusicXML 4.0 scores, and ASCII tablature. Depends only on `ovt_core`.

## Components

- **`beat_tracker.h` (`TrackBeats`)**
  - Implements Ellis (2007) dynamic programming beat tracking over a Gaussian-smoothed, normalized spectral-flux onset envelope.
  - Estimates the global tempo period via unbiased autocorrelation weighted by a log-Gaussian tempo prior centered at `prior_bpm` with width `prior_sigma_oct` octaves, refined with parabolic interpolation.
  - Runs the DP recurrence with transition penalty `-alpha * (log(tau / tau_0))^2` over `[round(0.5 * tau_0), round(2.0 * tau_0)]`, backtracks beat frames, aligns timestamps to the Hann window center, and selects downbeats using combined full-band and low-band (`<= 250 Hz`) onset accents.

- **`key_estimator.h` (`EstimateKey`, `EstimateKeyFromAudio`)**
  - Correlates a 12-bin pitch-class profile against the Krumhansl-Kessler (1990) major and minor probe-tone profiles across all 24 keys using Pearson correlation.
  - Maps winning keys to MusicXML circle-of-fifths values in `[-7, 7]` (minor keys inherit their relative major's fifths).
  - `EstimateKey` weights note events by `duration_sec * velocity`. `EstimateKeyFromAudio` folds STFT magnitudes (`fft_size = 4096`, `hop_size = 2048`) across MIDI pitches `36..95` using per-semitone bin averaging to avoid upper-octave bandwidth bias.

- **`quantizer.h` (`QuantizeNotes`)**
  - Maps `start_sec`/`end_sec` to fractional beat time via piecewise-linear interpolation across `BeatGrid::beats_sec` (extrapolating beyond endpoints with `BeatGrid::bpm`).
  - Snaps notes to tick granularity (`divisions` ticks per quarter note; e.g., `4` for 16ths, `12` for 16ths and triplets).
  - Splits notes crossing barlines into contiguous tied segments (`tie_start` / `tie_stop`) and flags simultaneous chord tones (`is_chord`) sharing the same global `start_tick`.

- **`tab_solver.h` (`SolveTablature`)**
  - Uses MusicXML 4.0 string numbering (`open_midi[0]` = string 1, highest-pitched string). Built-in tunings: `GuitarStandardTuning`, `GuitarDropDTuning`, `BassStandardTuning`, and `UkuleleStandardTuning`.
  - Groups simultaneous quantized notes by onset tick and runs Viterbi dynamic programming over valid distinct-string assignments (beam-capped by `max_states_per_step`).
  - Unary costs combine fretted span (heavy `stretch_penalty` above `comfort_span`), high-fret cost weighted slightly more on thicker lower strings, internal string gaps, and `open_string_bonus`. Transition costs penalize hand-position shift (`shift_weight`), melodic string skips (`string_skip_weight`), and breaking tied continuations across barlines.
  - **Out-of-range policy**: pitches outside `[min(open_midi), max(open_midi) + max_fret]` are octave-folded by the fewest octaves that fit inside the instrument range (preserving pitch class). `TabNote::midi_pitch` always equals `open_midi[string_number - 1] + fret`. Notes are skipped only when the tuning itself exposes no playable positions.

- **`musicxml_writer.h` (`RenderMusicXml`, `WriteMusicXml`)**
  - Emits `<score-partwise version="4.0">` with XML-escaped `<work-title>` and `<part-name>`, `<attributes>` (`<divisions>`, `<key>`, `<time>`, treble/bass `<clef>`, and optional `<staff-details lines="N">` with `<staff-tuning line="1..N">` ordered bottom-to-top), `<direction>` with `<sound tempo="..."/>`, exact rest padding, `<chord/>` tags, key-aware sharp/flat pitch spelling, duration decomposition with `<dot/>` and triplet `<time-modification>`, `<tie>`/`<tied>`, and `<notations><technical><string><fret>`.

- **`ascii_tab.h` (`RenderAsciiTab`)**
  - Formats `TabNote`s into aligned, line-wrapped multi-staff ASCII tablature with lowercase high-string disambiguation (`e, B, G, D, A, E` for standard guitar).

## Usage

```cpp
#include "overtone/notation/ascii_tab.h"
#include "overtone/notation/beat_tracker.h"
#include "overtone/notation/key_estimator.h"
#include "overtone/notation/musicxml_writer.h"
#include "overtone/notation/quantizer.h"
#include "overtone/notation/tab_solver.h"

auto beats = overtone::notation::TrackBeats(audio);
auto key = overtone::notation::EstimateKey(notes);
auto score = overtone::notation::QuantizeNotes(notes, beats, key, {.divisions = 4});
auto tabs = overtone::notation::SolveTablature(score, overtone::notation::GuitarStandardTuning());
std::string xml = overtone::notation::RenderMusicXml(score, tabs);
std::string ascii = overtone::notation::RenderAsciiTab(tabs);
```

## Build & Tests

Configured automatically by the root `CMakeLists.txt`:

```sh
cmake -S . -B build -G "MinGW Makefiles"
cmake --build build
ctest --test-dir build --output-on-failure
```

"""Render a small labeled corpus independently from the C++ pitch trainer."""

import argparse
import json
from pathlib import Path

import numpy as np

from eval_overtone import NoteEvent, write_smf_type0, write_wav_pcm16


def render(output: Path) -> None:
    rng = np.random.default_rng(873)
    rate = 44100
    clips = []
    for clip in range(12):
        name = f"phrase-{clip:02}"
        audio = rng.normal(0, 0.0005, rate * 4)
        notes = []
        for beat in range(8):
            root = rng.integers(48, 72)
            pitches = [root] if clip < 4 else [root, root + 7]
            if clip >= 8:
                pitches.append(root + 4)
            for pitch in pitches:
                start = 0.5 * beat + 0.04
                length = rng.uniform(0.22, 0.43)
                t = np.arange(int(length * rate)) / rate
                freq = 440 * 2 ** ((pitch - 69 + rng.uniform(-0.12, 0.12)) / 12)
                phase = 2 * np.pi * t * freq
                harmonics = sum(np.sin(h * phase) / h ** 1.6 for h in range(1, 7))
                envelope = np.minimum(1, 200 * np.minimum(t, length - t))
                envelope *= np.exp(-t * rng.uniform(0.5, 6))
                i = round(start * rate)
                audio[i:i + len(t)] += harmonics * envelope * rng.uniform(0.08, 0.22)
                notes.append(NoteEvent(start, start + length, int(pitch)))
        write_wav_pcm16(output / f"{name}.wav", audio, rate)
        write_smf_type0(output / f"{name}.mid", notes)
        clips.append({"id": name, "audio": f"{name}.wav", "ref_midi": f"{name}.mid"})
    (output / "manifest.json").write_text(json.dumps({"clips": clips}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)

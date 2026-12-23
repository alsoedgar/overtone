"""Fit the HPSS stereo vocal mask and build separate remix evaluation tracks.

The calibration only sees the vocal and accompaniment stems. The test set
also has percussion and bass, and can use an independent vocal recording.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from eval_overtone import read_wav, write_wav_pcm16


RATE = 44100
FFT = 2048
HOP = 512


def _pan(samples, position):
    angle = (position + 1) * np.pi / 4
    return np.array([[np.cos(angle)], [np.sin(angle)]]) * samples


def _track(seed, duration=2.0, voice=None):
    rng = np.random.default_rng(seed)
    t = np.arange(round(duration * RATE)) / RATE
    beat = rng.uniform(0.34, 0.62)
    root = rng.uniform(80, 137)
    if voice is None:
        pitch = root * rng.choice([2, 3, 4]) * (1 + 0.014 * np.sin(33 * t))
        pitch[t > duration / 2] *= 1.12
        phase = np.cumsum(pitch) * (2 * np.pi / RATE)
        voice = sum(np.sin(h * phase) / h for h in range(1, 9))
        voice *= 0.6 + 0.4 * np.sin(np.pi * t / beat)
    else:
        voice = voice[:len(t)] / max(1e-6, np.std(voice[:len(t)])) * 0.42
    vocals = _pan(voice, np.clip(rng.normal(0, 0.15), -0.45, 0.45))
    # Small room reflections decorrelate even a centered lead.
    delay = int(rng.uniform(0.005, 0.025) * RATE)
    vocals[0, delay:] += rng.uniform(0, 0.25) * vocals[1, :-delay]
    other = np.zeros_like(vocals)
    for interval in rng.choice([2, 2.5, 3, 4, 5, 6, 8], 3, replace=False):
        phase = 2 * np.pi * root * interval * t + rng.uniform(0, 2 * np.pi)
        part = np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.2 * np.sin(3 * phase)
        part *= np.exp(-rng.uniform(0.1, 5.0) * (t % beat))
        other += _pan(part, rng.uniform(-1, 1)) * rng.uniform(0.15, 0.6)
    bass = _pan(np.sin(2 * np.pi * root * t) * np.exp(-2 * (t % beat)), 0)
    hit = t % beat
    kick = np.sin(2 * np.pi * (65 + 70 * np.exp(-25 * hit)) * hit)
    drums = _pan(kick * np.exp(-15 * hit), 0)
    noise = rng.normal(size=len(t)) * np.exp(-35 * ((t + beat / 2) % beat))
    drums += _pan(noise, rng.uniform(-0.4, 0.4)) * 0.35
    return {"vocals": vocals, "other": other, "bass": bass * 0.7, "drums": drums}


def _spectrum(audio):
    padded = np.pad(audio, ((0, 0), (FFT // 2, FFT // 2)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT, axis=1)
    spectrum = np.fft.rfft(frames[:, ::HOP] * np.hanning(FFT), axis=-1)
    hz = np.fft.rfftfreq(FFT, 1 / RATE)
    return spectrum[:, :, (hz >= 360) & (hz <= 4000)]


def _smooth(power):
    frames = np.pad(power, ((1, 1), (0, 0)), mode="edge")
    return (frames[:-2] + 2 * frames[1:-1] + frames[2:]) / 4


def _loss_terms(track):
    """Return coefficients for the quadratic complex spectrum error."""
    target = _spectrum(track["vocals"])
    mix = target + _spectrum(track["other"])
    power = _smooth(np.sum(abs(mix) ** 2, axis=0))
    cross = _smooth(2 * (mix[0] * mix[1].conj()).real)
    corr = np.clip(cross / np.maximum(power, 1e-20), 0, 1)
    # A convex blend preserves the mono and hard-pan endpoints. Powers of
    # two need only three multiplies in the live separator.
    broad = corr ** 2
    delta = mix * (broad ** 4 - broad)
    error = mix * broad - target
    baseline = mix * ((cross / np.maximum(power, 1e-20) + 1) / 2) ** 2 - target
    return np.array([
        np.sum(abs(delta) ** 2), np.sum((error * delta.conj()).real),
        np.sum(abs(error) ** 2), np.sum(abs(baseline) ** 2),
    ]) / max(1e-12, np.sum(abs(mix) ** 2))


def _training_pairs(root):
    if root is None:
        for seed in range(64):
            yield _track(seed)
        return
    for path in sorted((root / "train").glob("*/vocals.wav")):
        voice, sr = read_wav(path)
        other, other_sr = read_wav(path.with_name("other.wav"))
        if (sr != RATE or other_sr != RATE or voice.shape != other.shape
                or voice.shape[0] != 2):
            raise ValueError(f"Expected aligned stereo 44.1 kHz WAV files at {path}")
        for start in range(0, voice.shape[1] - RATE + 1, RATE * 5):
            section = slice(start, start + RATE * 3)
            yield {"vocals": voice[:, section], "other": other[:, section]}


def fit(root):
    terms = [_loss_terms(track) for track in _training_pairs(root)]
    if not terms or not np.all(np.isfinite(terms)):
        raise ValueError("No usable training pairs")
    a, b, _, _ = np.mean(terms, axis=0)
    if a < 1e-12:
        raise ValueError("Training requires stereo variation")
    weight = float(np.clip(-b / a, 0, 1))
    a, b, c, original = np.mean([_loss_terms(_track(i)) for i in range(80, 96)], axis=0)
    print(f"Training pairs: {len(terms)}, narrow mask weight: {weight:.6f}")
    print(f"Synthetic validation loss (16 clips): {original:.6f} -> "
          f"{a * weight ** 2 + 2 * b * weight + c:.6f}")


def make_test_set(output, voice_path):
    clips = []
    for seed in range(100, 108):
        name = f"stereo-{seed}"
        if seed == 107 and voice_path:
            voice, sr = read_wav(voice_path)
            duration = min(10.0, voice.shape[1] / sr)
            if duration < 1:
                raise ValueError("Use at least one second of clean voice")
            samples = np.arange(round(duration * RATE)) * sr / RATE
            mono = np.interp(samples, np.arange(voice.shape[1]), voice.mean(axis=0))
            stems = _track(seed, duration, mono)
            name = "external-voice"
        else:
            stems = _track(seed, 3)
        mixture = sum(stems.values())
        scale = 0.85 / max(abs(x).max() for x in [mixture, *stems.values()])
        refs = {k: f"{name}/{k}.wav" for k in stems}
        for key, stem in stems.items():
            write_wav_pcm16(output / refs[key], stem * scale, RATE)
        path = f"{name}/mixture.wav"
        write_wav_pcm16(output / path, mixture * scale, RATE)
        clips.append({"id": name, "audio": path, "ref_stems": refs})
    (output / "manifest.json").write_text(json.dumps({"clips": clips}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="Use training WAV pairs under train/")
    parser.add_argument("--test-dir", type=Path, help="Write independent benchmark fixtures")
    parser.add_argument("--voice", type=Path, help="Clean WAV for the last test clip only")
    args = parser.parse_args()
    fit(args.data_root)
    if args.test_dir:
        make_test_set(args.test_dir, args.voice)

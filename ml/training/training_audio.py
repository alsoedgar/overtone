"""NumPy audio helpers for Overtone's offline trainers."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np


def resolve_splits(data_root: Path) -> tuple[Path, Path | None]:
    """Leave the official test split untouched, including during model selection."""
    train = data_root / "train"
    if not train.is_dir():
        return data_root, None
    for name in ("val", "valid", "validation"):
        folder = data_root / name
        if folder.is_dir():
            return train, folder
    return train, None


def note_intervals(messages) -> list[tuple[float, float, int]]:
    """Convert delta-second MIDI messages to sounding notes, including CC64."""
    down = defaultdict(list)
    sustained = defaultdict(list)
    pedal = set()
    events = []
    now = 0.0

    def release(key, starts):
        events.extend((start, now, key[1]) for start in starts if start < now)

    for msg in messages:
        now += msg.time
        if msg.type == "control_change" and msg.control == 64:
            if msg.value >= 64:
                pedal.add(msg.channel)
            else:
                pedal.discard(msg.channel)
                for key in list(sustained):
                    if key[0] == msg.channel:
                        release(key, sustained.pop(key))
        elif msg.type in ("note_on", "note_off"):
            key = (msg.channel, msg.note)
            if msg.type == "note_on" and msg.velocity > 0:
                release(key, sustained.pop(key, []))
                down[key].append(now)
            elif down[key]:
                start = down[key].pop(0)
                if msg.channel in pedal:
                    sustained[key].append(start)
                else:
                    release(key, [start])
    for pending in (down, sustained):
        for key, starts in pending.items():
            release(key, starts)
    return events


def output_frames(audio, sample_rate: int) -> int:
    if not audio.frames:
        raise ValueError(f"Empty recording: {audio.name}")
    return max(1, math.floor(audio.frames * sample_rate / audio.samplerate + 0.5))


def crop_start(length: int, size: int, index: int, count: int, *, training: bool) -> int:
    """Cover the recording in strata. Validation uses fixed, centered windows."""
    available = max(0, length - size)
    if training:
        return random.randint(index * available // count, (index + 1) * available // count)
    center = (index + 0.5) * length / count
    return max(0, min(round(center - size / 2), available))


@lru_cache(maxsize=8)
def _kernel(source_rate: int, sample_rate: int) -> np.ndarray:
    """The 256-phase Hann-windowed sinc filter from core/src/dsp.cpp."""
    cutoff = 0.90 * min(1.0, sample_rate / source_rate)
    radius = 16 / cutoff
    if radius > 4096:
        raise ValueError(f"Unsupported sampling rates {source_rate} -> {sample_rate}")
    taps = math.ceil(radius)
    x = np.arange(-taps, taps + 1) - np.arange(257)[:, None] / 256
    window = 0.5 * (1 + np.cos(np.pi * np.clip(x / radius, -1, 1)))
    return (cutoff * np.sinc(cutoff * x) * window).astype(np.float32)


def read_crop(audio, sample_rate: int, start: int, size: int, *, mono=False) -> np.ndarray:
    """Read part of a SoundFile in output-rate coordinates. Zero-pad short clips."""
    frames = min(size, max(0, output_frames(audio, sample_rate) - start))
    out = np.zeros((1 if mono else 2, size), dtype=np.float32)
    if not frames:
        return out
    step = audio.samplerate / sample_rate
    table = None if step == 1 else _kernel(audio.samplerate, sample_rate)
    radius = 0 if table is None else table.shape[1] // 2
    lo = max(0, math.floor(start * step) - radius)
    hi = min(audio.frames, math.floor((start + frames - 1) * step) + radius + 1)
    audio.seek(lo)
    data = audio.read(hi - lo, dtype="float32", always_2d=True)
    if len(data) != hi - lo or not np.isfinite(data).all():
        raise ValueError(f"Truncated or non-finite recording: {audio.name}")
    if mono:
        data = data.mean(axis=1, keepdims=True)
    if table is None:
        out[:, :frames] = data[:, :2].T
        return out

    # Keep temporary matrices bounded even when training with long segments.
    taps = np.arange(-radius, radius + 1)
    block_size = min(4096, 262144 // len(taps))
    for first in range(0, frames, block_size):
        last = min(frames, first + block_size)
        pos = (start + np.arange(first, last)) * step
        center = pos.astype(np.int64)
        phase = (pos - center) * 256
        index = phase.astype(np.int64)
        alpha = (phase - index).astype(np.float32)[:, None]
        w = table[index] * (1 - alpha) + table[index + 1] * alpha
        sample = center[:, None] - lo + taps
        w *= (sample >= 0) & (sample < len(data))
        w /= w.sum(axis=1, keepdims=True)
        sample = sample.clip(0, len(data) - 1)
        for ch in range(out.shape[0]):
            values = data[:, min(ch, data.shape[1] - 1)][sample]
            out[ch, first:last] = np.einsum("ij,ij->i", values, w)
    return out


def remix_batch(stems: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Vary levels and source combinations. Keep each target in its original slot."""
    batch, count, _, _ = stems.shape
    result = np.empty_like(stems)
    shuffle = batch > 1 and rng.random() < 0.5
    for slot in range(count):
        order = rng.permutation(batch) if shuffle else np.arange(batch)
        for row, source in enumerate(order):
            channels = stems[source, slot]
            if rng.random() < 0.5:
                channels = channels[::-1]
            gain = rng.uniform(0.25, 1.25)
            result[row, slot] = channels * (gain if rng.random() < 0.5 else -gain)
    # Include instrumental mixes and individual missing parts to train against
    # leakage into muted stems. Never erase the only active part.
    for row in range(batch):
        if rng.random() < 0.25:
            active = np.flatnonzero(np.max(np.abs(result[row]), axis=(1, 2)) > 1e-5)
            if len(active) > 1:
                slot = 3 if 3 in active and rng.random() < 0.5 else rng.choice(active)
                result[row, slot] = 0
    mix = result.sum(axis=1)
    scale = np.maximum(1, np.max(np.abs(mix), axis=(1, 2), keepdims=True))
    result /= scale[:, None]
    return mix / scale, result

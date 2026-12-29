"""Offline PyTorch full-range polyphonic transcriber trainer with ONNX export.

Defaults to the full 88-key range MIDI 21..108 (contour bins/semitone = 3),
matching BasicPitchConfig defaults across vocals, bass, guitar, and piano.
Uses a fixed Hann-windowed real/imag Conv1d DFT filterbank and a
frequency-preserving 2D CNN + residual dilated temporal Conv2d stack so
ONNX opset-17 export contains zero complex operators.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import pathlib
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

if __package__:
    from .training_audio import (
        accumulation_weight,
        crop_start,
        note_events_with_bends,
        note_intervals,
        output_frames,
        read_crop,
        resolve_splits,
    )
else:
    from training_audio import (
        accumulation_weight,
        crop_start,
        note_events_with_bends,
        note_intervals,
        output_frames,
        read_crop,
        resolve_splits,
    )

try:
    import mido
except ImportError:
    mido = None
try:
    import soundfile as sf
except ImportError:
    sf = None

DEFAULT_MIDI_OFFSET = 21
DEFAULT_NUM_PITCHES = 88
DEFAULT_CONTOUR_BINS = 3
BASIC_PITCH_WINDOW_SAMPLES = 43844
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_HOP_LENGTH = 256
DEFAULT_N_FFT = 2048
NUM_HARMONICS = 4


def parse_midi_notes(mid_path: pathlib.Path) -> List[Tuple[float, float, int]]:
    """Parse SMF note intervals (start_sec, end_sec, midi_pitch)."""
    if mido is None:
        raise ImportError("mido is required to parse MIDI datasets")
    return note_intervals(mido.MidiFile(str(mid_path)))


def parse_midi_notes_with_bends(
    mid_path: pathlib.Path, pitch_bend_range: float = 2.0
) -> List[Tuple[float, float, int, List[Tuple[float, float]]]]:
    """Parse SMF note intervals with per-note pitch-bend curves."""
    if mido is None:
        raise ImportError("mido is required to parse MIDI datasets")
    return note_events_with_bends(
        mido.MidiFile(str(mid_path)), pitch_bend_range=pitch_bend_range
    )


def events_to_targets(
    events: Sequence[Tuple[Any, ...]],
    start_sec: float,
    num_frames: int,
    hop_sec: float,
    midi_offset: int,
    num_pitches: int,
    contour_bins: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    notes = np.zeros((num_frames, num_pitches), dtype=np.float32)
    onsets = np.zeros((num_frames, num_pitches), dtype=np.float32)
    total_contour = num_pitches * contour_bins
    contours = np.zeros((num_frames, total_contour), dtype=np.float32)
    midi_max = midi_offset + num_pitches - 1
    win_end_sec = start_sec + num_frames * hop_sec
    center_offset = contour_bins // 2

    for ev in events:
        if len(ev) == 3:
            note_start, note_end, pitch = ev
            bend_curve = None
        else:
            note_start, note_end, pitch, bend_curve = ev
        if pitch < midi_offset or pitch > midi_max:
            continue
        if note_end <= start_sec or note_start >= win_end_sec:
            continue
        p = pitch - midi_offset
        rel_start = note_start - start_sec
        rel_end = note_end - start_sec
        f0 = max(0, min(num_frames - 1, int(round(rel_start / hop_sec))))
        f1 = max(f0 + 1, min(num_frames, int(round(rel_end / hop_sec))))
        notes[f0:f1, p] = 1.0
        if bend_curve:
            frame_times = start_sec + np.arange(f0, f1, dtype=np.float64) * hop_sec
            ts = np.fromiter((pt[0] for pt in bend_curve), dtype=np.float64)
            bs = np.fromiter((pt[1] for pt in bend_curve), dtype=np.float64)
            bends = np.interp(frame_times, ts, bs)
            bins = (
                np.rint((pitch + bends - midi_offset) * float(contour_bins)).astype(
                    np.int64
                )
                + center_offset
            )
            frames = np.arange(f0, f1, dtype=np.int64)
            valid = (bins >= 0) & (bins < total_contour)
            contours[frames[valid], bins[valid]] = 1.0
        else:
            contours[f0:f1, p * contour_bins + center_offset] = 1.0
        if rel_start >= 0.0:
            onsets[f0, p] = 1.0
            if f0 + 1 < num_frames:
                onsets[f0 + 1, p] = max(onsets[f0 + 1, p], 0.5)
    return notes, onsets, contours


def collect_audio_midi_pairs(
    roots: Sequence[pathlib.Path],
) -> List[Tuple[pathlib.Path, pathlib.Path]]:
    pairs: List[Tuple[pathlib.Path, pathlib.Path]] = []
    for root in roots:
        if not root.is_dir():
            raise SystemExit(f"Data root does not exist or is not a directory: {root}")
        pairs.extend(
            (w, w.with_suffix(".mid"))
            for w in sorted(root.rglob("*.wav"))
            if w.with_suffix(".mid").exists()
        )
    return pairs


def track_group_key(wav_path: pathlib.Path) -> str:
    """Group paired recordings (e.g. mic/pickup_mix) to prevent train/val leakage."""
    stem = wav_path.stem.lower()
    for suffix in ("_pickup_mix", "_hex_cln", "_mic", "_mix", "_hex"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def split_pairs(
    pairs: Sequence[Tuple[pathlib.Path, pathlib.Path]],
    val_split: float,
    seed: int,
) -> Tuple[List[Tuple[pathlib.Path, pathlib.Path]], List[Tuple[pathlib.Path, pathlib.Path]]]:
    if val_split <= 0.0:
        return list(pairs), []
    groups: Dict[str, List[Tuple[pathlib.Path, pathlib.Path]]] = defaultdict(list)
    for pair in pairs:
        groups[track_group_key(pair[0])].append(pair)
    keys = sorted(groups.keys())
    if len(keys) < 2:
        return list(pairs), []
    random.Random(seed).shuffle(keys)
    n_val = max(1, min(len(keys) - 1, int(round(len(keys) * val_split))))
    val_keys = set(keys[:n_val])
    train_pairs: List[Tuple[pathlib.Path, pathlib.Path]] = []
    val_pairs: List[Tuple[pathlib.Path, pathlib.Path]] = []
    for key in sorted(groups.keys()):
        target = val_pairs if key in val_keys else train_pairs
        target.extend(groups[key])
    return train_pairs, val_pairs


def _one_pole_eq_batch(
    x: torch.Tensor,
    sample_rate: int,
    hp_hz: torch.Tensor,
    lp_hz: torch.Tensor,
) -> torch.Tensor:
    """Causal 1-pole high-pass and low-pass filtering in batch via FFT."""
    n = x.shape[-1]
    n_fft = 1 << (n + 1024 - 1).bit_length()
    freqs = torch.fft.rfftfreq(
        n_fft, d=1.0 / float(sample_rate), device=x.device, dtype=torch.float32
    )
    omega = 2.0 * math.pi * freqs.unsqueeze(0) / float(sample_rate)
    z_inv = torch.complex(torch.cos(omega), -torch.sin(omega))

    nyq_guard = 0.45 * float(sample_rate)
    fc_hp = hp_hz.clamp(min=20.0, max=nyq_guard * 0.5).unsqueeze(1)
    fc_lp = torch.clamp(
        torch.maximum(lp_hz, fc_hp.squeeze(1) + 50.0), max=nyq_guard
    ).unsqueeze(1)

    a_hp = torch.exp(-2.0 * math.pi * fc_hp / float(sample_rate))
    h_hp = (0.5 * (1.0 + a_hp)) * (1.0 - z_inv) / (1.0 - a_hp * z_inv)

    a_lp = torch.exp(-2.0 * math.pi * fc_lp / float(sample_rate))
    h_lp = (1.0 - a_lp) / (1.0 - a_lp * z_inv)

    spec = torch.fft.rfft(x.to(torch.float32), n=n_fft, dim=-1)
    return torch.fft.irfft(spec * h_hp * h_lp, n=n_fft, dim=-1)[..., :n].to(x.dtype)


def _soft_knee_compress_batch(
    x: torch.Tensor,
    sample_rate: int,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    win = max(16, int(round(sample_rate * 0.015)))
    padded_sq = F.pad(x.unsqueeze(1).square(), (win - 1, 0))
    rms_env = torch.sqrt(
        F.avg_pool1d(padded_sq, kernel_size=win, stride=1).squeeze(1) + 1e-8
    )
    padded_abs = F.pad(x.unsqueeze(1).abs(), (win - 1, 0))
    peak_env = F.max_pool1d(padded_abs, kernel_size=win, stride=1).squeeze(1)
    env = 0.7 * rms_env + 0.3 * peak_env

    b = x.shape[0]
    thresh_db = torch.empty((b, 1), device=x.device, dtype=x.dtype).uniform_(-24.0, -8.0)
    ratio = torch.empty((b, 1), device=x.device, dtype=x.dtype).uniform_(2.0, 6.0)
    knee_db = 6.0
    slope = 1.0 - 1.0 / ratio

    env_db = 20.0 * torch.log10(env.clamp_min(1e-5))
    over = env_db - thresh_db
    gr_hard = -slope * over
    gr_knee = -slope * (over + 0.5 * knee_db).square() / (2.0 * knee_db)
    gr_db = torch.where(
        over > 0.5 * knee_db,
        gr_hard,
        torch.where(over >= -0.5 * knee_db, gr_knee, torch.zeros_like(over)),
    )
    comp = x * torch.pow(10.0, gr_db / 20.0)

    orig_rms = torch.sqrt(x.square().mean(dim=-1, keepdim=True) + 1e-8)
    comp_rms = torch.sqrt(comp.square().mean(dim=-1, keepdim=True) + 1e-8)
    makeup = torch.clamp(orig_rms / comp_rms, min=1.0, max=2.5)
    comp = torch.where(orig_rms > 1e-4, comp * makeup, comp)
    return torch.where(active_mask.unsqueeze(1), comp, x)


def _room_reverb_batch(
    x: torch.Tensor,
    sample_rate: int,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    """Vectorized 4-tap early-reflection reverb with zero host-device syncs."""
    tap_mults = (1.0, 1.37, 1.79, 2.31)
    tap_gains = (0.55, 0.35, 0.22, 0.14)
    gain_sum = sum(tap_gains)
    b, n = x.shape
    base_ms = torch.empty((b,), device=x.device, dtype=torch.float32).uniform_(30.0, 140.0)
    wet = torch.empty((b, 1), device=x.device, dtype=x.dtype).uniform_(0.05, 0.22)
    pos = torch.arange(n, device=x.device, dtype=torch.long).unsqueeze(0)
    rev = torch.zeros_like(x)
    for mult, g in zip(tap_mults, tap_gains):
        delays = (
            torch.round(base_ms * (sample_rate * mult / 1000.0))
            .to(torch.long)
            .unsqueeze(1)
        )
        src_idx = pos - delays
        valid = (src_idx >= 0) & (delays > 0) & (delays < n)
        gathered = torch.gather(x, dim=1, index=src_idx.clamp(min=0, max=max(0, n - 1)))
        rev = rev + (g / gain_sum) * torch.where(
            valid, gathered, torch.zeros_like(gathered)
        )
    out = (1.0 - wet) * x + wet * rev
    return torch.where(active_mask.unsqueeze(1), out, x)


def apply_fx_augmentation(audio_bnc: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Vectorized batch waveform FX chain run during training only (outside ONNX)."""
    x = audio_bnc.squeeze(-1)
    b = x.shape[0]
    device = x.device
    dtype = x.dtype

    gain = torch.empty((b, 1), device=device, dtype=dtype).uniform_(0.65, 1.35)
    x = x * gain

    drv_mask = torch.rand(b, device=device) < 0.55
    drive = torch.empty((b, 1), device=device, dtype=dtype).uniform_(1.5, 6.0)
    peak = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    od = torch.tanh(drive * (x / peak)) / torch.tanh(drive) * peak
    x = torch.where(drv_mask.unsqueeze(1), od, x)

    eq_mask = torch.rand(b, device=device) < 0.65
    hp_hz = torch.empty(b, device=device, dtype=dtype).uniform_(60.0, 180.0)
    lp_hz = torch.empty(b, device=device, dtype=dtype).uniform_(2800.0, 9500.0)
    eq_x = _one_pole_eq_batch(x, sample_rate, hp_hz, lp_hz)
    x = torch.where(eq_mask.unsqueeze(1), eq_x, x)

    comp_mask = torch.rand(b, device=device) < 0.50
    x = _soft_knee_compress_batch(x, sample_rate, comp_mask)

    rev_mask = torch.rand(b, device=device) < 0.45
    x = _room_reverb_batch(x, sample_rate, rev_mask)

    noise_mask = torch.rand(b, device=device) < 0.50
    std = torch.empty((b, 1), device=device, dtype=dtype).uniform_(0.0, 0.006)
    noise = torch.randn_like(x) * std
    x = torch.where(noise_mask.unsqueeze(1), x + noise, x)

    return x.unsqueeze(-1)


class AudioMidiDataset(Dataset):
    def __init__(
        self,
        root: Optional[pathlib.Path],
        sample_rate: int,
        hop_length: int,
        midi_offset: int,
        num_pitches: int,
        contour_bins: int,
        augment: bool = True,
        random_crop: bool = True,
        pairs: Optional[Sequence[Tuple[pathlib.Path, pathlib.Path]]] = None,
        crops_per_track: int = 1,
        pitch_bend_range: float = 2.0,
        pair_root_indices: Optional[Sequence[int]] = None,
    ) -> None:
        if pairs is not None:
            self.pairs = list(pairs)
        elif root is not None:
            self.pairs = collect_audio_midi_pairs([root])
        else:
            self.pairs = []
        if pair_root_indices is not None:
            if len(pair_root_indices) != len(self.pairs):
                raise ValueError(
                    f"pair_root_indices length ({len(pair_root_indices)}) must match pairs ({len(self.pairs)})"
                )
            root_ids = [int(i) for i in pair_root_indices]
        else:
            root_ids = [0] * len(self.pairs)
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.midi_offset = midi_offset
        self.num_pitches = num_pitches
        self.contour_bins = contour_bins
        self.augment = augment
        self.random_crop = random_crop
        self.pitch_bend_range = float(pitch_bend_range)
        self._event_cache: Dict[
            pathlib.Path, List[Tuple[float, float, int, List[Tuple[float, float]]]]
        ] = {}
        self.examples = []
        self.example_root_indices: List[int] = []
        for (wav, mid), root_idx in zip(self.pairs, root_ids):
            count = crops_per_track
            if not random_crop:
                if sf is None:
                    raise ImportError("soundfile is required to load WAV datasets")
                n = output_frames(sf.info(wav), sample_rate)
                count = min(count, max(1, n // BASIC_PITCH_WINDOW_SAMPLES))
            self.examples.extend((wav, mid, i, count) for i in range(count))
            self.example_root_indices.extend([root_idx] * count)

    def __len__(self) -> int:
        return len(self.examples)

    def _get_events(
        self, mid_path: pathlib.Path
    ) -> List[Tuple[float, float, int, List[Tuple[float, float]]]]:
        cached = self._event_cache.get(mid_path)
        if cached is None:
            cached = parse_midi_notes_with_bends(
                mid_path, pitch_bend_range=self.pitch_bend_range
            )
            self._event_cache[mid_path] = cached
        return cached

    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        wav_path, mid_path, segment, count = self.examples[index]
        if sf is None:
            raise ImportError("soundfile is required to load WAV datasets")
        with sf.SoundFile(wav_path) as audio:
            length = output_frames(audio, self.sample_rate)
            start = crop_start(
                length, BASIC_PITCH_WINDOW_SAMPLES, segment, count, training=self.random_crop
            )
            crop = read_crop(
                audio, self.sample_rate, start, BASIC_PITCH_WINDOW_SAMPLES, mono=True
            )[0]
        start_sec = start / float(self.sample_rate)

        if self.augment:
            crop *= random.uniform(0.7, 1.25)
            if random.random() < 0.5:
                noise_std = random.uniform(0.0, 0.005)
                crop += np.random.normal(0.0, noise_std, size=crop.shape).astype(
                    np.float32
                )

        n_frames = 1 + BASIC_PITCH_WINDOW_SAMPLES // self.hop_length
        hop_sec = self.hop_length / float(self.sample_rate)
        notes, onsets, contours = events_to_targets(
            self._get_events(mid_path),
            start_sec,
            n_frames,
            hop_sec,
            self.midi_offset,
            self.num_pitches,
            self.contour_bins,
        )
        return (
            torch.from_numpy(crop[:, None]),
            torch.from_numpy(notes),
            torch.from_numpy(onsets),
            torch.from_numpy(contours),
        )


class SyntheticAudioMidiDataset(Dataset):
    """Generates harmonic polyphonic clips across bass, guitar, vocals, and piano."""

    def __init__(
        self,
        num_items: int,
        sample_rate: int,
        hop_length: int,
        midi_offset: int,
        num_pitches: int,
        contour_bins: int,
        transpose: int = 0,
    ) -> None:
        self.transpose = transpose
        self.num_items = num_items
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.midi_offset = midi_offset
        self.num_pitches = num_pitches
        self.contour_bins = contour_bins
        self._chords = (
            (28, 40, 52, 64),  # bass/guitar low range
            (36, 48, 60, 67),  # vocal/piano mid range
            (45, 57, 69, 81),
            (55, 67, 79, 96),  # upper piano range
        )

    def __len__(self) -> int:
        return self.num_items

    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = BASIC_PITCH_WINDOW_SAMPLES
        t = np.arange(n, dtype=np.float32) / float(self.sample_rate)
        mono = np.zeros(n, dtype=np.float32)
        midi_max = self.midi_offset + self.num_pitches - 1
        chord = self._chords[index % len(self._chords)]
        events: List[Tuple[float, float, int]] = []
        for idx_n, raw_pitch in enumerate(chord):
            pitch = int(np.clip(raw_pitch + self.transpose, self.midi_offset, midi_max))
            start = 0.1 + 0.25 * idx_n
            end = min(1.85, start + 0.9)
            events.append((start, end, pitch))
            freq = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
            mask = (t >= start) & (t < end)
            dt = t[mask] - start
            env = np.minimum(1.0, dt / 0.02) * np.exp(-1.5 * dt)
            tone = (
                0.55 * np.sin(2.0 * np.pi * freq * dt)
                + 0.25 * np.sin(4.0 * np.pi * freq * dt)
                + 0.15 * np.sin(6.0 * np.pi * freq * dt)
            )
            mono[mask] += (0.2 * env * tone).astype(np.float32)

        n_frames = 1 + n // self.hop_length
        hop_sec = self.hop_length / float(self.sample_rate)
        notes, onsets, contours = events_to_targets(
            events,
            0.0,
            n_frames,
            hop_sec,
            self.midi_offset,
            self.num_pitches,
            self.contour_bins,
        )
        return (
            torch.from_numpy(mono[:, None]),
            torch.from_numpy(notes),
            torch.from_numpy(onsets),
            torch.from_numpy(contours),
        )


def build_dft_kernels(
    n_fft: int,
    max_bins: Optional[int] = None,
    scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fixed periodic-Hann real and imaginary DFT Conv1d filterbanks."""
    full_bins = n_fft // 2 + 1
    n_bins = full_bins if max_bins is None else max(1, min(full_bins, int(max_bins)))
    win = torch.hann_window(n_fft, periodic=True, dtype=torch.float64) * float(scale)
    n = torch.arange(n_fft, dtype=torch.float64)
    k = torch.arange(n_bins, dtype=torch.float64)
    angle = 2.0 * math.pi * k[:, None] * n[None, :] / float(n_fft)
    real_k = (torch.cos(angle) * win[None, :]).to(torch.float32).unsqueeze(1)
    imag_k = (-torch.sin(angle) * win[None, :]).to(torch.float32).unsqueeze(1)
    return real_k, imag_k


def build_harmonic_filterbank(
    sample_rate: int,
    n_fft: int,
    midi_offset: int,
    num_pitches: int,
    contour_bins: int,
    num_harmonics: int = NUM_HARMONICS,
    c_start: int = 0,
    c_end: Optional[int] = None,
    max_bins: Optional[int] = None,
) -> torch.Tensor:
    """Triangular filterbank mapping linear FFT bins to [H * (c_end-c_start), n_bins]."""
    full_bins = n_fft // 2 + 1
    n_bins = full_bins if max_bins is None else max(1, min(full_bins, int(max_bins)))
    freq_bins = torch.arange(n_bins, dtype=torch.float64) * (sample_rate / float(n_fft))
    bin_hz = sample_rate / float(n_fft)
    total_contour = num_pitches * contour_bins
    c_hi = total_contour if c_end is None else min(total_contour, int(c_end))
    c_lo = max(0, min(c_hi, int(c_start)))
    span = c_hi - c_lo
    center_offset = contour_bins // 2
    bank = torch.zeros((num_harmonics, span, n_bins), dtype=torch.float32)

    for local_idx, c_idx in enumerate(range(c_lo, c_hi)):
        pitch_idx = c_idx // contour_bins
        sub = c_idx % contour_bins
        midi_val = midi_offset + pitch_idx + (sub - center_offset) / float(contour_bins)
        f0 = 440.0 * (2.0 ** ((midi_val - 69.0) / 12.0))
        for h_idx in range(num_harmonics):
            fh = f0 * float(h_idx + 1)
            if fh >= sample_rate * 0.5:
                continue
            half_bw = max(bin_hz, fh * (2.0 ** (1.0 / (2.0 * contour_bins * 12.0)) - 1.0))
            dist = torch.abs(freq_bins - fh)
            weights = torch.clamp(1.0 - dist / half_bw, min=0.0)
            w_sum = float(weights.sum().item())
            if w_sum > 0.0:
                bank[h_idx, local_idx] = (weights / w_sum).to(torch.float32)
    return bank.reshape(num_harmonics * span, n_bins)


def build_low_res_split(
    sample_rate: int,
    base_n_fft: int,
    low_n_fft: int,
    midi_offset: int,
    num_pitches: int,
    contour_bins: int,
    low_midi_cutoff: float = 52.0,
    num_harmonics: int = NUM_HARMONICS,
) -> Tuple[int, int]:
    """Compute (low_contour_count, low_n_bins) for multi-resolution low-end DFT."""
    total_contour = num_pitches * contour_bins
    center_offset = contour_bins // 2
    low_c = 0
    max_midi = float(midi_offset)
    for c_idx in range(total_contour):
        pitch_idx = c_idx // contour_bins
        sub = c_idx % contour_bins
        midi_val = midi_offset + pitch_idx + (sub - center_offset) / float(contour_bins)
        if midi_val < low_midi_cutoff:
            low_c = c_idx + 1
            max_midi = midi_val
        else:
            break
    if low_c == 0:
        return 0, 0
    max_f0 = 440.0 * (2.0 ** ((max_midi - 69.0) / 12.0))
    low_bin_hz = sample_rate / float(low_n_fft)
    max_hz = min(sample_rate * 0.5, num_harmonics * max_f0 + 4.0 * low_bin_hz)
    low_n_bins = min(low_n_fft // 2 + 1, int(math.ceil(max_hz / low_bin_hz)) + 2)
    return low_c, low_n_bins


class DilatedTemporalBlock(nn.Module):
    """Pitch-equivariant residual dilated temporal Conv2d block."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=(1, 3),
                padding=(0, dilation),
                dilation=(1, dilation),
            ),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class WideRangeTranscriber(nn.Module):
    """Frequency-preserving harmonic CNN + dilated temporal stack (opset-17 safe)."""

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        n_fft: int = DEFAULT_N_FFT,
        hop_length: int = DEFAULT_HOP_LENGTH,
        midi_offset: int = DEFAULT_MIDI_OFFSET,
        num_pitches: int = DEFAULT_NUM_PITCHES,
        contour_bins: int = DEFAULT_CONTOUR_BINS,
        num_harmonics: int = NUM_HARMONICS,
        multi_res_fft: bool = False,
        low_n_fft: int = 8192,
        low_midi_cutoff: float = 52.0,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.midi_offset = midi_offset
        self.num_pitches = num_pitches
        self.contour_bins = contour_bins
        self.num_harmonics = num_harmonics
        self.num_contour_bins = num_pitches * contour_bins
        self.multi_res_fft = bool(multi_res_fft)
        self.low_n_fft = int(low_n_fft)
        self.low_midi_cutoff = float(low_midi_cutoff)

        low_c = 0
        if self.multi_res_fft:
            low_c, low_n_bins = build_low_res_split(
                sample_rate,
                n_fft,
                self.low_n_fft,
                midi_offset,
                num_pitches,
                contour_bins,
                self.low_midi_cutoff,
                num_harmonics,
            )
        self.low_contour_bins = low_c
        self.hi_contour_bins = self.num_contour_bins - low_c

        if self.low_contour_bins > 0:
            # Normalize low-res Hann window gain to match base n_fft magnitude scale.
            low_real, low_imag = build_dft_kernels(
                self.low_n_fft,
                max_bins=low_n_bins,
                scale=float(n_fft) / float(self.low_n_fft),
            )
            low_fb = build_harmonic_filterbank(
                sample_rate,
                self.low_n_fft,
                midi_offset,
                num_pitches,
                contour_bins,
                num_harmonics,
                c_start=0,
                c_end=self.low_contour_bins,
                max_bins=low_n_bins,
            )
            self.register_buffer("low_dft_real", low_real)
            self.register_buffer("low_dft_imag", low_imag)
            self.register_buffer("low_harm_fb", low_fb)

        if self.hi_contour_bins > 0:
            dft_real, dft_imag = build_dft_kernels(n_fft)
            harm_fb = build_harmonic_filterbank(
                sample_rate,
                n_fft,
                midi_offset,
                num_pitches,
                contour_bins,
                num_harmonics,
                c_start=self.low_contour_bins,
                c_end=self.num_contour_bins,
            )
            self.register_buffer("dft_real", dft_real)
            self.register_buffer("dft_imag", dft_imag)
            self.register_buffer("harm_fb", harm_fb)

        self.stem = nn.Sequential(
            nn.Conv2d(num_harmonics, 32, kernel_size=(7, 3), padding=(3, 1)),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.contour_res = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(5, 5), padding=(2, 2)),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(32),
        )
        self.contour_head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 1, kernel_size=(1, 1)),
        )
        # Stride along frequency equals contour_bins so each output row maps 1:1 to a semitone.
        self.pitch_conv = nn.Sequential(
            nn.Conv2d(
                32,
                24,
                kernel_size=(contour_bins, 3),
                stride=(contour_bins, 1),
                padding=(0, 1),
            ),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.temp_blocks = nn.Sequential(
            DilatedTemporalBlock(24, dilation=1),
            DilatedTemporalBlock(24, dilation=2),
            DilatedTemporalBlock(24, dilation=4),
        )
        self.note_head = nn.Conv2d(24, 1, kernel_size=(1, 1))
        self.onset_head = nn.Sequential(
            nn.Conv2d(25, 16, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 1, kernel_size=(1, 1)),
        )

    def _compute_harmonics(self, wav: torch.Tensor) -> torch.Tensor:
        b = wav.shape[0]
        parts: List[torch.Tensor] = []
        if self.low_contour_bins > 0:
            re_l = F.conv1d(
                wav,
                self.low_dft_real,
                stride=self.hop_length,
                padding=self.low_n_fft // 2,
            )
            im_l = F.conv1d(
                wav,
                self.low_dft_imag,
                stride=self.hop_length,
                padding=self.low_n_fft // 2,
            )
            mag_l = torch.log1p(torch.sqrt(re_l * re_l + im_l * im_l + 1e-8))
            low_harm = torch.matmul(self.low_harm_fb, mag_l).reshape(
                b, self.num_harmonics, self.low_contour_bins, -1
            )
            parts.append(low_harm)
        if self.hi_contour_bins > 0:
            re = F.conv1d(
                wav, self.dft_real, stride=self.hop_length, padding=self.n_fft // 2
            )
            im = F.conv1d(
                wav, self.dft_imag, stride=self.hop_length, padding=self.n_fft // 2
            )
            mag = torch.log1p(torch.sqrt(re * re + im * im + 1e-8))
            hi_harm = torch.matmul(self.harm_fb, mag).reshape(
                b, self.num_harmonics, self.hi_contour_bins, -1
            )
            parts.append(hi_harm)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)

    def forward_logits(
        self, audio_bnc: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wav = audio_bnc.transpose(1, 2)  # [B, 1, N]
        if torch.is_autocast_enabled():
            with torch.amp.autocast(
                device_type=audio_bnc.device.type, enabled=False
            ):
                harm = self._compute_harmonics(wav.float())
        else:
            harm = self._compute_harmonics(wav)

        c_feat = self.stem(harm)
        c_feat = F.silu(c_feat + self.contour_res(c_feat))
        contour_map = self.contour_head(c_feat)  # [B, 1, P*B, T]

        p_feat = self.pitch_conv(c_feat)  # [B, 24, P, T]
        p_feat = self.temp_blocks(p_feat)
        note_map = self.note_head(p_feat)  # [B, 1, P, T]
        onset_map = self.onset_head(torch.cat([p_feat, note_map], dim=1))  # [B, 1, P, T]

        note_logits = note_map.squeeze(1).transpose(1, 2)  # [B, T, P]
        onset_logits = onset_map.squeeze(1).transpose(1, 2)  # [B, T, P]
        contour_logits = contour_map.squeeze(1).transpose(1, 2)  # [B, T, P*B]
        return note_logits, onset_logits, contour_logits

    def forward(
        self, audio_bnc: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        note_logits, onset_logits, contour_logits = self.forward_logits(audio_bnc)
        return (
            torch.sigmoid(note_logits),
            torch.sigmoid(onset_logits),
            torch.sigmoid(contour_logits),
        )


def export_and_verify(
    model: WideRangeTranscriber,
    out_onnx: pathlib.Path,
    hop_length: int,
    num_pitches: int,
    contour_bins: int,
) -> None:
    model = model.cpu().eval()
    dummy = torch.zeros(1, BASIC_PITCH_WINDOW_SAMPLES, 1, dtype=torch.float32)

    export_kwargs = dict(
        input_names=["input_2"],
        output_names=["note", "onset", "contour"],
        dynamic_axes={
            "input_2": {0: "batch"},
            "note": {0: "batch"},
            "onset": {0: "batch"},
            "contour": {0: "batch"},
        },
        opset_version=17,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy, str(out_onnx), **export_kwargs)

    import onnx
    import onnxruntime as ort

    graph = onnx.load(str(out_onnx))
    onnx.checker.check_model(graph)

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    expected_frames = 1 + BASIC_PITCH_WINDOW_SAMPLES // hop_length
    rng = np.random.default_rng(0)
    sample_in = rng.normal(0.0, 0.1, size=(1, BASIC_PITCH_WINDOW_SAMPLES, 1)).astype(
        np.float32
    )
    outputs = sess.run(["note", "onset", "contour"], {"input_2": sample_in})
    if len(outputs) != 3:
        raise RuntimeError(f"Expected 3 ONNX outputs, got {len(outputs)}")

    expected_shapes = [
        ("note", (1, expected_frames, num_pitches)),
        ("onset", (1, expected_frames, num_pitches)),
        ("contour", (1, expected_frames, num_pitches * contour_bins)),
    ]
    for arr, (name, expected_shape) in zip(outputs, expected_shapes):
        if arr.shape != expected_shape:
            raise RuntimeError(
                f"ONNX output '{name}' shape mismatch: got {arr.shape}, expected {expected_shape}"
            )
        if not np.isfinite(arr).all():
            raise RuntimeError(f"ONNX output '{name}' contains non-finite values")
        if arr.min() < 0.0 or arr.max() > 1.0:
            raise RuntimeError(
                f"ONNX output '{name}' outside [0, 1]: [{arr.min():.4f}, {arr.max():.4f}]"
            )
    print(
        f"Verified ORT inference: input_2={sample_in.shape} -> "
        f"note={outputs[0].shape} onset={outputs[1].shape} contour={outputs[2].shape}"
    )


def _f1_from_counts(tp: torch.Tensor, fp: torch.Tensor, total_pos: torch.Tensor) -> torch.Tensor:
    denom = tp + fp + total_pos
    return torch.where(denom > 0, (2.0 * tp.float()) / denom.float().clamp_min(1.0), torch.zeros_like(denom, dtype=torch.float32))


def calibrate_thresholds_from_logits(
    note_logits: torch.Tensor,
    onset_logits: torch.Tensor,
    note_targets: torch.Tensor,
    onset_targets: torch.Tensor,
    thresholds: Sequence[float] = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80),
) -> Dict[str, Any]:
    """Select (note_thresh, onset_thresh) via exact histogram reverse-cumsum sweep."""
    t_list = [float(t) for t in thresholds]
    edges = torch.tensor(t_list, dtype=torch.float32, device=note_logits.device)
    nb = len(t_list) + 1
    bn = torch.bucketize(torch.sigmoid(note_logits.float()).reshape(-1), edges, right=True)
    bo = torch.bucketize(torch.sigmoid(onset_logits.float()).reshape(-1), edges, right=True)
    tn = note_targets.reshape(-1) >= 0.5
    to = onset_targets.reshape(-1) >= 0.5

    n_pos_h = torch.bincount(bn[tn], minlength=nb)
    n_neg_h = torch.bincount(bn[~tn], minlength=nb)
    o_pos_h = torch.bincount(bo[to], minlength=nb)
    o_neg_h = torch.bincount(bo[~to], minlength=nb)
    idx2d = bn * nb + bo
    g_pos_h = torch.bincount(idx2d[to], minlength=nb * nb).reshape(nb, nb)
    g_neg_h = torch.bincount(idx2d[~to], minlength=nb * nb).reshape(nb, nb)
    return _summarize_threshold_histograms(
        t_list, n_pos_h, n_neg_h, o_pos_h, o_neg_h, g_pos_h, g_neg_h
    )


def _summarize_threshold_histograms(
    t_list: List[float],
    n_pos_h: torch.Tensor,
    n_neg_h: torch.Tensor,
    o_pos_h: torch.Tensor,
    o_neg_h: torch.Tensor,
    g_pos_h: torch.Tensor,
    g_neg_h: torch.Tensor,
) -> Dict[str, Any]:
    tp_n = torch.flip(torch.cumsum(torch.flip(n_pos_h, [0]), 0), [0])[1:]
    fp_n = torch.flip(torch.cumsum(torch.flip(n_neg_h, [0]), 0), [0])[1:]
    f1_n = _f1_from_counts(tp_n, fp_n, n_pos_h.sum())

    tp_o = torch.flip(torch.cumsum(torch.flip(o_pos_h, [0]), 0), [0])[1:]
    fp_o = torch.flip(torch.cumsum(torch.flip(o_neg_h, [0]), 0), [0])[1:]
    f1_o = _f1_from_counts(tp_o, fp_o, o_pos_h.sum())

    tp_g = torch.flip(
        torch.cumsum(
            torch.cumsum(torch.flip(g_pos_h, [0, 1]), dim=0),
            dim=1,
        ),
        [0, 1],
    )[1:, 1:]
    fp_g = torch.flip(
        torch.cumsum(
            torch.cumsum(torch.flip(g_neg_h, [0, 1]), dim=0),
            dim=1,
        ),
        [0, 1],
    )[1:, 1:]
    f1_g = _f1_from_counts(tp_g, fp_g, g_pos_h.sum())

    combined = 0.5 * (f1_n.unsqueeze(1) + f1_g)
    flat_idx = int(torch.argmax(combined).item())
    k = len(t_list)
    best_ni, best_oi = divmod(flat_idx, k)
    ung_ni = int(torch.argmax(f1_n).item())
    ung_oi = int(torch.argmax(f1_o).item())

    return {
        "note_thresh": t_list[best_ni],
        "onset_thresh": t_list[best_oi],
        "val_frame_f1": float(f1_n[best_ni].item()),
        "val_onset_f1": float(f1_o[ung_oi].item()),
        "val_gated_onset_f1": float(f1_g[best_ni, best_oi].item()),
        "val_combined_f1": float(combined[best_ni, best_oi].item()),
        "ungated_best_note_thresh": t_list[ung_ni],
        "ungated_best_onset_thresh": t_list[ung_oi],
        "threshold_grid": t_list,
    }


def sweep_validation_thresholds(
    model: WideRangeTranscriber,
    val_loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float32,
    pin_mem: bool = False,
    thresholds: Sequence[float] = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80),
) -> Dict[str, Any]:
    """Sweep (note_thresh, onset_thresh) across validation logits in constant memory."""
    t_list = [float(t) for t in thresholds]
    edges = torch.tensor(t_list, dtype=torch.float32, device=device)
    nb = len(t_list) + 1
    n_pos_h = torch.zeros(nb, dtype=torch.long, device=device)
    n_neg_h = torch.zeros(nb, dtype=torch.long, device=device)
    o_pos_h = torch.zeros(nb, dtype=torch.long, device=device)
    o_neg_h = torch.zeros(nb, dtype=torch.long, device=device)
    g_pos_h = torch.zeros((nb, nb), dtype=torch.long, device=device)
    g_neg_h = torch.zeros((nb, nb), dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        for audio, notes, onsets, _contours in val_loader:
            audio = audio.to(device, non_blocking=pin_mem)
            notes_d = notes.to(device, non_blocking=pin_mem)
            onsets_d = onsets.to(device, non_blocking=pin_mem)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                l_n, l_o, _l_c = model.forward_logits(audio)
            bn = torch.bucketize(torch.sigmoid(l_n.float()).reshape(-1), edges, right=True)
            bo = torch.bucketize(torch.sigmoid(l_o.float()).reshape(-1), edges, right=True)
            tn = notes_d.reshape(-1) >= 0.5
            to = onsets_d.reshape(-1) >= 0.5
            n_pos_h += torch.bincount(bn[tn], minlength=nb)
            n_neg_h += torch.bincount(bn[~tn], minlength=nb)
            o_pos_h += torch.bincount(bo[to], minlength=nb)
            o_neg_h += torch.bincount(bo[~to], minlength=nb)
            idx2d = bn * nb + bo
            g_pos_h += torch.bincount(idx2d[to], minlength=nb * nb).reshape(nb, nb)
            g_neg_h += torch.bincount(idx2d[~to], minlength=nb * nb).reshape(nb, nb)

    return _summarize_threshold_histograms(
        t_list,
        n_pos_h.cpu(),
        n_neg_h.cpu(),
        o_pos_h.cpu(),
        o_neg_h.cpu(),
        g_pos_h.cpu(),
        g_neg_h.cpu(),
    )


def macro_transcription_f1(
    counts: torch.Tensor, root_indices: Sequence[int]
) -> float:
    """Give each validation corpus equal weight, then average note and onset F1.

    Rows are validation examples in loader order. Each has two sets of
    (true positives, false positives, false negatives), one per task.
    Pool counts within each corpus before computing the two ratios so that
    crops containing rests don't receive a per-crop score.
    """
    if not root_indices or counts.shape != (len(root_indices), 2, 3):
        raise ValueError("Expected note and onset counts for each validation example")
    ids = torch.as_tensor(root_indices, dtype=torch.long, device="cpu")
    groups, indices = ids.unique(return_inverse=True)
    totals = torch.zeros((len(groups), 2, 3), dtype=torch.float64)
    totals.index_add_(0, indices, counts.to(device="cpu", dtype=torch.float64))
    tp, fp, fn = totals.unbind(-1)
    denom = 2 * tp + fp + fn
    return float((2 * tp / denom.clamp_min(1)).mean())


def compute_balanced_sample_weights(
    example_root_indices: Sequence[int],
    dataset_weights: Sequence[float],
) -> List[float]:
    """Compute per-example weights so each dataset contributes proportional to ``dataset_weights``."""
    if not example_root_indices:
        return []
    counts: Dict[int, int] = defaultdict(int)
    for r_idx in example_root_indices:
        if r_idx < 0 or r_idx >= len(dataset_weights):
            raise ValueError(
                f"Root index {r_idx} out of range for {len(dataset_weights)} dataset weight(s)"
            )
        counts[r_idx] += 1
    weights: List[float] = []
    for r_idx in example_root_indices:
        w = float(dataset_weights[r_idx])
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"Dataset weight for root {r_idx} must be finite and > 0, got {w}")
        weights.append(w / float(counts[r_idx]))
    return weights


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int = 0,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Cosine LR decay with optional linear warmup over the first ``warmup_epochs`` epochs."""
    total = max(1, int(epochs))
    warmup = max(0, int(warmup_epochs))
    if warmup == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total)

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        decay_epochs = max(1, total - warmup)
        progress = min(1.0, float(epoch_idx - warmup) / float(decay_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def load_transcriber_checkpoint_weights(
    model: WideRangeTranscriber,
    ckpt_path: pathlib.Path,
    device: torch.device,
    *,
    midi_offset: int,
    num_pitches: int,
    contour_bins: int,
    n_fft: int,
    multi_res_fft: bool,
    low_n_fft: int,
    low_midi_cutoff: float,
) -> Any:
    """Load model weights from a ``.pt`` state_dict or ``.last.pt`` dict after config checks."""
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(payload, dict) and "model" in payload:
        for key, expected in (
            ("midi_offset", midi_offset),
            ("num_pitches", num_pitches),
            ("contour_bins", contour_bins),
            ("n_fft", n_fft),
            ("multi_res_fft", bool(multi_res_fft)),
        ):
            if key in payload and payload[key] != expected:
                raise SystemExit(
                    f"Checkpoint {key} mismatch: got {payload[key]}, expected {expected}"
                )
        if multi_res_fft:
            if "low_n_fft" in payload and int(payload["low_n_fft"]) != low_n_fft:
                raise SystemExit(
                    f"Checkpoint low_n_fft mismatch: got {payload['low_n_fft']}, expected {low_n_fft}"
                )
            if "low_midi_cutoff" in payload and float(payload["low_midi_cutoff"]) != float(low_midi_cutoff):
                raise SystemExit(
                    f"Checkpoint low_midi_cutoff mismatch: got {payload['low_midi_cutoff']}, expected {low_midi_cutoff}"
                )
        model.load_state_dict(payload["model"])
    else:
        model.load_state_dict(payload)
    return payload


def eval_metrics_at_thresholds(
    model: WideRangeTranscriber,
    val_loader: DataLoader,
    device: torch.device,
    note_thresh: float,
    onset_thresh: float,
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float32,
    pin_mem: bool = False,
) -> Dict[str, Any]:
    """Compute frame, ungated onset, and note-gated onset F1 at fixed thresholds."""
    tp = fp = fn = 0
    o_tp = o_fp = o_fn = 0
    g_tp = g_fp = g_fn = 0
    num_examples = 0

    model.eval()
    with torch.no_grad():
        for audio, notes, onsets, _contours in val_loader:
            audio = audio.to(device, non_blocking=pin_mem)
            notes_d = notes.to(device, non_blocking=pin_mem)
            onsets_d = onsets.to(device, non_blocking=pin_mem)
            num_examples += int(audio.shape[0])
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                l_n, l_o, _l_c = model.forward_logits(audio)
            pred_n = torch.sigmoid(l_n.float()) >= float(note_thresh)
            true_n = notes_d >= 0.5
            tp += int((pred_n & true_n).sum().item())
            fp += int((pred_n & ~true_n).sum().item())
            fn += int((~pred_n & true_n).sum().item())

            pred_o = torch.sigmoid(l_o.float()) >= float(onset_thresh)
            true_o = onsets_d >= 0.5
            o_tp += int((pred_o & true_o).sum().item())
            o_fp += int((pred_o & ~true_o).sum().item())
            o_fn += int((~pred_o & true_o).sum().item())

            pred_g = pred_o & pred_n
            g_tp += int((pred_g & true_o).sum().item())
            g_fp += int((pred_g & ~true_o).sum().item())
            g_fn += int((~pred_g & true_o).sum().item())

    n_den = 2 * tp + fp + fn
    o_den = 2 * o_tp + o_fp + o_fn
    g_den = 2 * g_tp + g_fp + g_fn
    return {
        "val_frame_f1": (2.0 * tp / float(n_den)) if n_den > 0 else 0.0,
        "val_onset_f1": (2.0 * o_tp / float(o_den)) if o_den > 0 else 0.0,
        "val_gated_onset_f1": (2.0 * g_tp / float(g_den)) if g_den > 0 else 0.0,
        "num_examples": num_examples,
    }


def _disambiguate_root_names(roots: Sequence[pathlib.Path]) -> List[str]:
    base_names = [r.name or str(r) for r in roots]
    counts: Dict[str, int] = defaultdict(int)
    for name in base_names:
        counts[name] += 1
    out: List[str] = []
    for idx, (root, name) in enumerate(zip(roots, base_names)):
        if counts[name] > 1:
            parent = root.parent.name
            out.append(f"{parent}/{name}" if parent else f"{name}_{idx}")
        else:
            out.append(name)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and export an ONNX opset-17 polyphonic transcriber."
    )
    parser.add_argument(
        "--data-root",
        type=pathlib.Path,
        nargs="+",
        default=None,
        help="One or more directories containing <track>.wav + <track>.mid pairs.",
    )
    parser.add_argument(
        "--dataset-weights",
        type=float,
        nargs="+",
        default=None,
        help="Per-root sampling weights matching --data-root order (uses WeightedRandomSampler).",
    )
    parser.add_argument("--out-onnx", type=pathlib.Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crops-per-track", type=int, default=4)
    parser.add_argument("--val-crops", type=int, default=3)
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--hop-length", type=int, default=DEFAULT_HOP_LENGTH)
    parser.add_argument("--n-fft", type=int, default=DEFAULT_N_FFT)
    parser.add_argument(
        "--multi-res-fft",
        action="store_true",
        help="Combine base STFT with a longer Hann DFT filterbank for low notes (<52 MIDI).",
    )
    parser.add_argument(
        "--low-n-fft",
        type=int,
        choices=(4096, 8192),
        default=8192,
        help="FFT size for low-end branch when --multi-res-fft is enabled.",
    )
    parser.add_argument(
        "--low-midi-cutoff",
        type=float,
        default=52.0,
        help="MIDI pitch cutoff below which the low-end DFT branch is used.",
    )
    parser.add_argument(
        "--pitch-bend-range",
        type=float,
        default=2.0,
        help="Default MIDI pitchwheel range in semitones (overridden by RPN 0/0).",
    )
    parser.add_argument("--midi-offset", type=int, default=DEFAULT_MIDI_OFFSET)
    parser.add_argument("--num-pitches", type=int, default=DEFAULT_NUM_PITCHES)
    parser.add_argument("--contour-bins", type=int, default=DEFAULT_CONTOUR_BINS)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay (default: 1e-4).",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=0,
        help="Number of linear LR warmup epochs before cosine decay (default: 0).",
    )
    parser.add_argument("--note-pos-weight", type=float, default=4.0)
    parser.add_argument("--onset-pos-weight", type=float, default=10.0)
    parser.add_argument("--contour-pos-weight", type=float, default=4.0)
    parser.add_argument(
        "--augment-fx",
        action="store_true",
        help="Enable batch waveform FX augmentation (overdrive, EQ, comp, reverb, noise).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker count (0 is safest on Windows).",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable CUDA mixed precision (bf16 if supported, else fp16 + GradScaler).",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        help="Gradient accumulation micro-batches per optimizer step.",
    )
    parser.add_argument(
        "--init-weights",
        type=pathlib.Path,
        default=None,
        help="Warm-start model weights from a .pt or .last.pt checkpoint with a fresh optimizer/schedule.",
    )
    parser.add_argument(
        "--resume",
        type=pathlib.Path,
        default=None,
        help="Resume from a .last.pt checkpoint dict or legacy .pt state_dict.",
    )
    parser.add_argument(
        "--eval-per-root",
        action="store_true",
        help="Evaluate and print calibrated val_frame_f1 and val_onset_f1 separately per --data-root.",
    )
    parser.add_argument(
        "--select-metric",
        choices=("loss", "f1", "macro-f1"),
        default="f1",
        help="Select by loss, pooled frame F1 (f1), or equal-weight per-dataset "
        "frame and onset F1 (macro-f1).",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.15,
        help="Fraction of grouped tracks held out deterministically for validation.",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=0,
        help="PyTorch CPU intra-op thread count (0 keeps default).",
    )
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run a self-contained synthetic training + export + ORT check.",
    )
    args = parser.parse_args()

    if not args.synthetic_smoke and not args.data_root:
        parser.error("--data-root is required unless --synthetic-smoke is set")
    if args.init_weights is not None and args.resume is not None:
        parser.error("--init-weights and --resume are mutually exclusive")
    if args.augment_fx and args.no_augment:
        parser.error("--augment-fx and --no-augment are mutually exclusive")
    if not (0.0 <= args.val_split < 1.0):
        parser.error("--val-split must be in [0.0, 1.0)")
    if args.sample_rate < 1 or args.hop_length < 1:
        parser.error("Sample rate and hop length must be positive")
    if min(args.crops_per_track, args.val_crops, args.epochs, args.batch_size) < 1:
        parser.error("Crop counts, epochs and batch size must be positive")
    if args.num_threads < 0 or args.num_workers < 0 or args.grad_accum < 1:
        parser.error("--num-threads >= 0, --num-workers >= 0, and --grad-accum >= 1 required")
    if args.warmup_epochs < 0:
        parser.error("--warmup-epochs must be >= 0")
    if args.weight_decay < 0.0:
        parser.error("--weight-decay must be >= 0.0")
    if args.dataset_weights is not None:
        if any(not math.isfinite(w) or w <= 0.0 for w in args.dataset_weights):
            parser.error("--dataset-weights entries must be finite and > 0.0")
        if not args.synthetic_smoke and len(args.dataset_weights) != len(args.data_root):
            parser.error(
                f"--dataset-weights count ({len(args.dataset_weights)}) must match "
                f"--data-root count ({len(args.data_root)})"
            )
    if args.pitch_bend_range < 0.0:
        parser.error("--pitch-bend-range must be non-negative")
    if args.num_pitches <= 0 or args.contour_bins <= 0:
        raise SystemExit("--num-pitches and --contour-bins must be positive")
    if args.n_fft <= 0 or args.n_fft % 2 != 0:
        raise SystemExit("--n-fft must be a positive even integer")

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    root_names: List[str] = []
    val_pairs_by_root: Dict[int, List[Tuple[pathlib.Path, pathlib.Path]]] = defaultdict(list)
    train_sampler: Optional[WeightedRandomSampler] = None

    if args.synthetic_smoke:
        root_names = ["synthetic"]
        ds: Dataset = SyntheticAudioMidiDataset(
            num_items=max(2, min(args.batch_size, 4)),
            sample_rate=args.sample_rate,
            hop_length=args.hop_length,
            midi_offset=args.midi_offset,
            num_pitches=args.num_pitches,
            contour_bins=args.contour_bins,
        )
        val_ds: Optional[Dataset] = (
            SyntheticAudioMidiDataset(
                num_items=2,
                transpose=1,
                sample_rate=args.sample_rate,
                hop_length=args.hop_length,
                midi_offset=args.midi_offset,
                num_pitches=args.num_pitches,
                contour_bins=args.contour_bins,
            )
            if args.val_split > 0.0
            else None
        )
        epochs = min(args.epochs, 2)
    else:
        assert args.data_root is not None
        root_names = _disambiguate_root_names(args.data_root)
        train_pairs: List[Tuple[pathlib.Path, pathlib.Path]] = []
        train_root_ids: List[int] = []
        val_pairs: List[Tuple[pathlib.Path, pathlib.Path]] = []
        val_root_ids: List[int] = []

        for root_idx, root in enumerate(args.data_root):
            train_dir, val_dir = resolve_splits(root)
            r_train = collect_audio_midi_pairs([train_dir])
            if val_dir is not None:
                r_val = collect_audio_midi_pairs([val_dir])
                train_ids = {track_group_key(wav) for wav, _ in r_train}
                if any(track_group_key(wav) in train_ids for wav, _ in r_val):
                    raise SystemExit(
                        f"Overlapping recording groups in train and validation folders under {root}"
                    )
            else:
                r_train, r_val = split_pairs(r_train, args.val_split, args.seed)
            train_pairs.extend(r_train)
            train_root_ids.extend([root_idx] * len(r_train))
            val_pairs.extend(r_val)
            val_root_ids.extend([root_idx] * len(r_val))
            if r_val:
                val_pairs_by_root[root_idx].extend(r_val)

        if not train_pairs and not val_pairs:
            roots_str = ", ".join(str(r) for r in args.data_root)
            raise SystemExit(f"No wav+mid pairs found under {roots_str}")
        if not train_pairs:
            raise SystemExit("No training wav+mid pairs found after splitting")

        ds = AudioMidiDataset(
            None,
            args.sample_rate,
            args.hop_length,
            args.midi_offset,
            args.num_pitches,
            args.contour_bins,
            augment=(not args.no_augment and not args.augment_fx),
            random_crop=True,
            pairs=train_pairs,
            crops_per_track=args.crops_per_track,
            pitch_bend_range=args.pitch_bend_range,
            pair_root_indices=train_root_ids,
        )
        val_ds = (
            AudioMidiDataset(
                None,
                args.sample_rate,
                args.hop_length,
                args.midi_offset,
                args.num_pitches,
                args.contour_bins,
                augment=False,
                random_crop=False,
                pairs=val_pairs,
                crops_per_track=args.val_crops,
                pitch_bend_range=args.pitch_bend_range,
                pair_root_indices=val_root_ids,
            )
            if val_pairs
            else None
        )
        print(
            f"Loaded {len(train_pairs) + len(val_pairs)} pairs from {len(args.data_root)} root(s): "
            f"train={len(train_pairs)} val={len(val_pairs)}"
        )
        if args.dataset_weights is not None and len(ds) > 0:
            sample_weights = compute_balanced_sample_weights(
                ds.example_root_indices, args.dataset_weights
            )
            train_sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(ds),
                replacement=True,
            )
            weight_desc = ", ".join(
                f"{name}={w:g}" for name, w in zip(root_names, args.dataset_weights)
            )
            print(f"Using WeightedRandomSampler with dataset weights: {weight_desc}")
        epochs = args.epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_scaler)
        if device.type == "cuda"
        else None
    )
    pin_mem = device.type == "cuda"

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
            persistent_workers=(args.num_workers > 0),
        )
        if val_ds is not None and len(val_ds) > 0
        else None
    )
    model = WideRangeTranscriber(
        sample_rate=args.sample_rate,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        midi_offset=args.midi_offset,
        num_pitches=args.num_pitches,
        contour_bins=args.contour_bins,
        multi_res_fft=args.multi_res_fft,
        low_n_fft=args.low_n_fft,
        low_midi_cutoff=args.low_midi_cutoff,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = build_lr_scheduler(opt, epochs=epochs, warmup_epochs=args.warmup_epochs)

    pw_note = torch.tensor([args.note_pos_weight], device=device)
    pw_onset = torch.tensor([args.onset_pos_weight], device=device)
    pw_contour = torch.tensor([args.contour_pos_weight], device=device)

    args.out_onnx.parent.mkdir(parents=True, exist_ok=True)
    ckpt = args.out_onnx.with_suffix(".pt")
    last_ckpt = args.out_onnx.with_suffix(".last.pt")
    start_epoch = 0
    best_val_loss = float("inf")
    best_val_f1 = -1.0
    best_weights: Optional[pathlib.Path] = None

    if args.init_weights is not None:
        load_transcriber_checkpoint_weights(
            model,
            args.init_weights,
            device,
            midi_offset=args.midi_offset,
            num_pitches=args.num_pitches,
            contour_bins=args.contour_bins,
            n_fft=args.n_fft,
            multi_res_fft=args.multi_res_fft,
            low_n_fft=args.low_n_fft,
            low_midi_cutoff=args.low_midi_cutoff,
        )
        print(
            f"Initialized model weights from {args.init_weights} "
            f"(warm-start fine-tuning, fresh optimizer/schedule at epoch 0)"
        )
    elif args.resume is not None:
        payload = load_transcriber_checkpoint_weights(
            model,
            args.resume,
            device,
            midi_offset=args.midi_offset,
            num_pitches=args.num_pitches,
            contour_bins=args.contour_bins,
            n_fft=args.n_fft,
            multi_res_fft=args.multi_res_fft,
            low_n_fft=args.low_n_fft,
            low_midi_cutoff=args.low_midi_cutoff,
        )
        if isinstance(payload, dict) and "model" in payload:
            if "optimizer" in payload:
                opt.load_state_dict(payload["optimizer"])
            if "scheduler" in payload:
                sched.load_state_dict(payload["scheduler"])
            if scaler is not None and payload.get("scaler") is not None:
                scaler.load_state_dict(payload["scaler"])
            start_epoch = int(payload.get("epoch", 0))
            candidate = args.resume.with_name(
                args.resume.name.removesuffix(".last.pt") + ".pt"
            )
            if (
                payload.get("select_metric") == args.select_metric
                and args.resume.name.endswith(".last.pt")
                and candidate.is_file()
            ):
                best_weights = candidate
                best_val_loss = float(payload.get("best_val_loss", float("inf")))
                best_val_f1 = float(payload.get("best_val_f1", -1.0))
            print(
                f"Resumed checkpoint {args.resume} at epoch {start_epoch} "
                f"(best_val_loss={best_val_loss:.4f} best_val_f1={best_val_f1:.3f})"
            )
        else:
            print(f"Loaded model weights from {args.resume} (starting fresh schedule)")

    if start_epoch >= epochs:
        print(f"Checkpoint already at epoch {start_epoch} >= target {epochs}; calibrating & exporting.")

    for epoch in range(start_epoch + 1, epochs + 1):
        model.train()
        total = 0.0
        opt.zero_grad(set_to_none=True)
        num_batches = len(loader)
        for batch_idx, (audio, notes, onsets, contours) in enumerate(loader):
            audio = audio.to(device, non_blocking=pin_mem)
            if args.augment_fx:
                audio = apply_fx_augmentation(audio, args.sample_rate)
            notes_d = notes.to(device, non_blocking=pin_mem)
            onsets_d = onsets.to(device, non_blocking=pin_mem)
            contours_d = contours.to(device, non_blocking=pin_mem)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                l_n, l_o, l_c = model.forward_logits(audio)
            loss = (
                F.binary_cross_entropy_with_logits(
                    l_n.float(), notes_d.float(), pos_weight=pw_note
                )
                + 2.0
                * F.binary_cross_entropy_with_logits(
                    l_o.float(), onsets_d.float(), pos_weight=pw_onset
                )
                + F.binary_cross_entropy_with_logits(
                    l_c.float(), contours_d.float(), pos_weight=pw_contour
                )
            )
            loss_scaled = loss * accumulation_weight(
                batch_idx, args.batch_size, len(ds), args.grad_accum
            )
            if use_scaler and scaler is not None:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            should_step = (
                (batch_idx + 1) % args.grad_accum == 0
                or (batch_idx + 1) == num_batches
            )
            if should_step:
                if use_scaler and scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=False
                    )
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                opt.zero_grad(set_to_none=True)
            total += float(loss.detach().item())
        sched.step()
        train_loss = total / max(1, num_batches)

        if val_loader is not None:
            model.eval()
            val_total = 0.0
            validation_counts = []
            with torch.no_grad():
                for audio, notes, onsets, contours in val_loader:
                    audio = audio.to(device, non_blocking=pin_mem)
                    notes_d = notes.to(device, non_blocking=pin_mem)
                    onsets_d = onsets.to(device, non_blocking=pin_mem)
                    contours_d = contours.to(device, non_blocking=pin_mem)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        l_n, l_o, l_c = model.forward_logits(audio)
                    v_loss = (
                        F.binary_cross_entropy_with_logits(
                            l_n.float(), notes_d.float(), pos_weight=pw_note
                        )
                        + 2.0
                        * F.binary_cross_entropy_with_logits(
                            l_o.float(), onsets_d.float(), pos_weight=pw_onset
                        )
                        + F.binary_cross_entropy_with_logits(
                            l_c.float(), contours_d.float(), pos_weight=pw_contour
                        )
                    )
                    val_total += float(v_loss.item()) * audio.shape[0]
                    pred_n = torch.sigmoid(l_n.float()) >= 0.5
                    true_n = notes_d >= 0.5
                    pred_o = torch.sigmoid(l_o.float()) >= 0.5
                    true_o = onsets_d >= 0.5
                    validation_counts.append(torch.stack([
                        torch.stack([
                            (pred & truth).sum((1, 2)),
                            (pred & ~truth).sum((1, 2)),
                            (~pred & truth).sum((1, 2)),
                        ], dim=-1)
                        for pred, truth in ((pred_n, true_n), (pred_o, true_o))
                    ], dim=1))
            val_loss = val_total / max(1, len(val_loader.dataset))
            counts = torch.cat(validation_counts).cpu()
            (tp, fp, fn), (o_tp, o_fp, o_fn) = counts.sum(0).tolist()
            denom = 2 * tp + fp + fn
            frame_f1 = (2.0 * tp / float(denom)) if denom > 0 else 0.0
            o_denom = 2 * o_tp + o_fp + o_fn
            onset_f1 = (2.0 * o_tp / float(o_denom)) if o_denom > 0 else 0.0
            selection_f1 = frame_f1
            if args.select_metric == "macro-f1":
                root_ids = getattr(val_loader.dataset, "example_root_indices", [0] * len(counts))
                selection_f1 = macro_transcription_f1(counts, root_ids)
            if args.select_metric != "loss":
                improved = (selection_f1 > best_val_f1) or (
                    selection_f1 == best_val_f1 and val_loss < best_val_loss
                )
            else:
                improved = val_loss < best_val_loss
            marker = ""
            if improved:
                best_val_loss = val_loss
                best_val_f1 = selection_f1
                torch.save(model.state_dict(), ckpt)
                best_weights = ckpt
                marker = " *"
            print(
                f"epoch {epoch:03d} loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} val_frame_f1={frame_f1:.3f} "
                f"val_onset_f1={onset_f1:.3f} selection_f1={selection_f1:.4f}{marker}"
            )
        else:
            torch.save(model.state_dict(), ckpt)
            best_weights = ckpt
            print(f"epoch {epoch:03d} loss={train_loss:.4f}")

        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict() if (use_scaler and scaler is not None) else None,
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "best_val_f1": best_val_f1,
                "select_metric": args.select_metric,
                "sample_rate": args.sample_rate,
                "n_fft": args.n_fft,
                "hop_length": args.hop_length,
                "midi_offset": args.midi_offset,
                "num_pitches": args.num_pitches,
                "contour_bins": args.contour_bins,
                "multi_res_fft": bool(args.multi_res_fft),
                "low_n_fft": args.low_n_fft,
                "low_midi_cutoff": args.low_midi_cutoff,
            },
            last_ckpt,
        )

    if best_weights is not None:
        model.load_state_dict(torch.load(best_weights, map_location=device, weights_only=True))
    elif ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

    if val_loader is not None:
        cal = sweep_validation_thresholds(
            model,
            val_loader,
            device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            pin_mem=pin_mem,
        )
        cal.update(
            {
                "model": args.out_onnx.name,
                "midi_offset": args.midi_offset,
                "num_pitches": args.num_pitches,
                "contour_bins": args.contour_bins,
                "sample_rate": args.sample_rate,
                "hop_length": args.hop_length,
                "n_fft": args.n_fft,
                "multi_res_fft": bool(args.multi_res_fft),
                "low_n_fft": args.low_n_fft if args.multi_res_fft else None,
                "low_midi_cutoff": args.low_midi_cutoff if args.multi_res_fft else None,
                "select_metric": args.select_metric,
                "best_val_loss": None if not math.isfinite(best_val_loss) else best_val_loss,
                "best_val_f1": None if best_val_f1 < 0.0 else best_val_f1,
            }
        )
        if args.eval_per_root:
            per_root: Dict[str, Dict[str, Any]] = {}
            if args.synthetic_smoke:
                r_metrics = eval_metrics_at_thresholds(
                    model,
                    val_loader,
                    device,
                    cal["note_thresh"],
                    cal["onset_thresh"],
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    pin_mem=pin_mem,
                )
                per_root[root_names[0]] = r_metrics
                print(
                    f"Per-root eval [{root_names[0]}]: "
                    f"val_frame_f1={r_metrics['val_frame_f1']:.3f} "
                    f"val_onset_f1={r_metrics['val_onset_f1']:.3f} "
                    f"val_gated_onset_f1={r_metrics['val_gated_onset_f1']:.3f}"
                )
            else:
                for root_idx, r_val_pairs in sorted(val_pairs_by_root.items()):
                    r_name = root_names[root_idx]
                    r_ds = AudioMidiDataset(
                        None,
                        args.sample_rate,
                        args.hop_length,
                        args.midi_offset,
                        args.num_pitches,
                        args.contour_bins,
                        augment=False,
                        random_crop=False,
                        pairs=r_val_pairs,
                        crops_per_track=args.val_crops,
                        pitch_bend_range=args.pitch_bend_range,
                    )
                    if len(r_ds) == 0:
                        continue
                    r_loader = DataLoader(
                        r_ds,
                        batch_size=args.batch_size,
                        shuffle=False,
                        num_workers=args.num_workers,
                        pin_memory=pin_mem,
                    )
                    r_metrics = eval_metrics_at_thresholds(
                        model,
                        r_loader,
                        device,
                        cal["note_thresh"],
                        cal["onset_thresh"],
                        use_amp=use_amp,
                        amp_dtype=amp_dtype,
                        pin_mem=pin_mem,
                    )
                    per_root[r_name] = r_metrics
                    print(
                        f"Per-root eval [{r_name}]: "
                        f"val_frame_f1={r_metrics['val_frame_f1']:.3f} "
                        f"val_onset_f1={r_metrics['val_onset_f1']:.3f} "
                        f"val_gated_onset_f1={r_metrics['val_gated_onset_f1']:.3f} "
                        f"(crops={r_metrics['num_examples']})"
                    )
            cal["per_root"] = per_root
        cal_path = pathlib.Path(f"{args.out_onnx}.calibration.json")
        cal_path.write_text(json.dumps(cal, indent=2), encoding="utf-8")
        print(
            f"Calibrated thresholds: note_thresh={cal['note_thresh']:.2f} "
            f"onset_thresh={cal['onset_thresh']:.2f} "
            f"(frame_f1={cal['val_frame_f1']:.3f} "
            f"gated_onset_f1={cal['val_gated_onset_f1']:.3f} "
            f"ungated_onset_f1={cal['val_onset_f1']:.3f}) -> {cal_path}"
        )

    export_and_verify(
        model, args.out_onnx, args.hop_length, args.num_pitches, args.contour_bins
    )
    midi_max = args.midi_offset + args.num_pitches - 1
    print(
        f"Exported ONNX transcriber (MIDI {args.midi_offset}-{midi_max}, "
        f"{args.num_pitches} pitches x {args.contour_bins} contour bins) "
        f"to {args.out_onnx}"
    )


if __name__ == "__main__":
    main()

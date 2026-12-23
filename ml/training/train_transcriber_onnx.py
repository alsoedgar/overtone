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
import math
import pathlib
import random
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

if __package__:
    from .training_audio import crop_start, note_intervals, output_frames, read_crop, resolve_splits
else:
    from training_audio import crop_start, note_intervals, output_frames, read_crop, resolve_splits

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


def events_to_targets(
    events: List[Tuple[float, float, int]],
    start_sec: float,
    num_frames: int,
    hop_sec: float,
    midi_offset: int,
    num_pitches: int,
    contour_bins: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    notes = np.zeros((num_frames, num_pitches), dtype=np.float32)
    onsets = np.zeros((num_frames, num_pitches), dtype=np.float32)
    contours = np.zeros((num_frames, num_pitches * contour_bins), dtype=np.float32)
    midi_max = midi_offset + num_pitches - 1
    win_end_sec = start_sec + num_frames * hop_sec
    center_offset = contour_bins // 2

    for note_start, note_end, pitch in events:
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
    if not bool(active_mask.any().item()):
        return x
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
    if not bool(active_mask.any().item()):
        return x
    tap_mults = (1.0, 1.37, 1.79, 2.31)
    tap_gains = (0.55, 0.35, 0.22, 0.14)
    gain_sum = sum(tap_gains)
    n = x.shape[-1]
    out = x.clone()
    for i in range(x.shape[0]):
        if not bool(active_mask[i].item()):
            continue
        base_ms = float(torch.empty((), device=x.device).uniform_(30.0, 140.0).item())
        wet = float(torch.empty((), device=x.device).uniform_(0.05, 0.22).item())
        dry = x[i]
        rev = torch.zeros_like(dry)
        for mult, g in zip(tap_mults, tap_gains):
            d = int(round(sample_rate * base_ms * mult / 1000.0))
            if 0 < d < n:
                rev[d:] += (g / gain_sum) * dry[:-d]
        out[i] = (1.0 - wet) * dry + wet * rev
    return out


def apply_fx_augmentation(audio_bnc: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Batch waveform FX chain run during training only (outside ONNX graph)."""
    x = audio_bnc.squeeze(-1)
    b = x.shape[0]
    device = x.device
    dtype = x.dtype

    gain = torch.empty((b, 1), device=device, dtype=dtype).uniform_(0.65, 1.35)
    x = x * gain

    drv_mask = torch.rand(b, device=device) < 0.55
    if bool(drv_mask.any().item()):
        drive = torch.empty((b, 1), device=device, dtype=dtype).uniform_(1.5, 6.0)
        peak = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
        od = torch.tanh(drive * (x / peak)) / torch.tanh(drive) * peak
        x = torch.where(drv_mask.unsqueeze(1), od, x)

    eq_mask = torch.rand(b, device=device) < 0.65
    if bool(eq_mask.any().item()):
        hp_hz = torch.empty(b, device=device, dtype=dtype).uniform_(60.0, 180.0)
        lp_hz = torch.empty(b, device=device, dtype=dtype).uniform_(2800.0, 9500.0)
        eq_x = _one_pole_eq_batch(x, sample_rate, hp_hz, lp_hz)
        x = torch.where(eq_mask.unsqueeze(1), eq_x, x)

    comp_mask = torch.rand(b, device=device) < 0.50
    x = _soft_knee_compress_batch(x, sample_rate, comp_mask)

    rev_mask = torch.rand(b, device=device) < 0.45
    x = _room_reverb_batch(x, sample_rate, rev_mask)

    noise_mask = torch.rand(b, device=device) < 0.50
    if bool(noise_mask.any().item()):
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
    ) -> None:
        if pairs is not None:
            self.pairs = list(pairs)
        elif root is not None:
            self.pairs = collect_audio_midi_pairs([root])
        else:
            self.pairs = []
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.midi_offset = midi_offset
        self.num_pitches = num_pitches
        self.contour_bins = contour_bins
        self.augment = augment
        self.random_crop = random_crop
        self._event_cache: Dict[pathlib.Path, List[Tuple[float, float, int]]] = {}
        self.examples = []
        for wav, mid in self.pairs:
            count = crops_per_track
            if not random_crop:
                if sf is None:
                    raise ImportError("soundfile is required to load WAV datasets")
                n = output_frames(sf.info(wav), sample_rate)
                count = min(count, max(1, n // BASIC_PITCH_WINDOW_SAMPLES))
            self.examples.extend((wav, mid, i, count) for i in range(count))

    def __len__(self) -> int:
        return len(self.examples)

    def _get_events(self, mid_path: pathlib.Path) -> List[Tuple[float, float, int]]:
        cached = self._event_cache.get(mid_path)
        if cached is None:
            cached = parse_midi_notes(mid_path)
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fixed periodic-Hann real and imaginary DFT Conv1d filterbanks."""
    n_bins = n_fft // 2 + 1
    win = torch.hann_window(n_fft, periodic=True, dtype=torch.float64)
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
) -> torch.Tensor:
    """Triangular filterbank mapping linear FFT bins to [H * P * B, n_bins]."""
    n_bins = n_fft // 2 + 1
    freq_bins = torch.linspace(0.0, sample_rate / 2.0, n_bins, dtype=torch.float64)
    bin_hz = sample_rate / float(n_fft)
    total_contour = num_pitches * contour_bins
    center_offset = contour_bins // 2
    bank = torch.zeros((num_harmonics, total_contour, n_bins), dtype=torch.float32)

    for c_idx in range(total_contour):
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
                bank[h_idx, c_idx] = (weights / w_sum).to(torch.float32)
    return bank.reshape(num_harmonics * total_contour, n_bins)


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
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.midi_offset = midi_offset
        self.num_pitches = num_pitches
        self.contour_bins = contour_bins
        self.num_harmonics = num_harmonics
        self.num_contour_bins = num_pitches * contour_bins

        dft_real, dft_imag = build_dft_kernels(n_fft)
        harm_fb = build_harmonic_filterbank(
            sample_rate, n_fft, midi_offset, num_pitches, contour_bins, num_harmonics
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

    def forward_logits(
        self, audio_bnc: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = audio_bnc.shape[0]
        wav = audio_bnc.transpose(1, 2)  # [B, 1, N]
        re = F.conv1d(
            wav, self.dft_real, stride=self.hop_length, padding=self.n_fft // 2
        )
        im = F.conv1d(
            wav, self.dft_imag, stride=self.hop_length, padding=self.n_fft // 2
        )
        mag = torch.log1p(torch.sqrt(re * re + im * im + 1e-8))  # [B, n_bins, T]
        harm = torch.matmul(self.harm_fb, mag).reshape(
            b, self.num_harmonics, self.num_contour_bins, -1
        )  # [B, H, P*B, T]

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
    parser.add_argument("--out-onnx", type=pathlib.Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crops-per-track", type=int, default=4)
    parser.add_argument("--val-crops", type=int, default=3)
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--hop-length", type=int, default=DEFAULT_HOP_LENGTH)
    parser.add_argument("--n-fft", type=int, default=DEFAULT_N_FFT)
    parser.add_argument("--midi-offset", type=int, default=DEFAULT_MIDI_OFFSET)
    parser.add_argument("--num-pitches", type=int, default=DEFAULT_NUM_PITCHES)
    parser.add_argument("--contour-bins", type=int, default=DEFAULT_CONTOUR_BINS)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--note-pos-weight", type=float, default=4.0)
    parser.add_argument("--onset-pos-weight", type=float, default=10.0)
    parser.add_argument("--contour-pos-weight", type=float, default=4.0)
    parser.add_argument(
        "--augment-fx",
        action="store_true",
        help="Enable batch waveform FX augmentation (overdrive, EQ, comp, reverb, noise).",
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
    if args.augment_fx and args.no_augment:
        parser.error("--augment-fx and --no-augment are mutually exclusive")
    if not (0.0 <= args.val_split < 1.0):
        parser.error("--val-split must be in [0.0, 1.0)")
    if args.sample_rate < 1 or args.hop_length < 1:
        parser.error("Sample rate and hop length must be positive")
    if min(args.crops_per_track, args.val_crops, args.epochs, args.batch_size) < 1:
        parser.error("Crop counts, epochs and batch size must be positive")
    if args.num_threads < 0:
        parser.error("--num-threads must be non-negative")
    if args.num_pitches <= 0 or args.contour_bins <= 0:
        raise SystemExit("--num-pitches and --contour-bins must be positive")
    if args.n_fft <= 0 or args.n_fft % 2 != 0:
        raise SystemExit("--n-fft must be a positive even integer")

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.synthetic_smoke:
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
        splits = [resolve_splits(root) for root in args.data_root]
        all_pairs = collect_audio_midi_pairs([train for train, _ in splits])
        explicit_val = collect_audio_midi_pairs([val for _, val in splits if val])
        if not all_pairs:
            roots_str = ", ".join(str(r) for r in args.data_root)
            raise SystemExit(f"No wav+mid pairs found under {roots_str}")
        if explicit_val:
            train_pairs, val_pairs = all_pairs, explicit_val
            train_ids = {track_group_key(wav) for wav, _ in train_pairs}
            if any(track_group_key(wav) in train_ids for wav, _ in val_pairs):
                raise SystemExit("Overlapping recording groups in train and validation folders")
        else:
            train_pairs, val_pairs = split_pairs(all_pairs, args.val_split, args.seed)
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
            )
            if val_pairs
            else None
        )
        print(
            f"Loaded {len(train_pairs) + len(val_pairs)} pairs from {len(args.data_root)} root(s): "
            f"train={len(train_pairs)} val={len(val_pairs)}"
        )
        epochs = args.epochs

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        if val_ds is not None and len(val_ds) > 0
        else None
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WideRangeTranscriber(
        sample_rate=args.sample_rate,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        midi_offset=args.midi_offset,
        num_pitches=args.num_pitches,
        contour_bins=args.contour_bins,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    pw_note = torch.tensor([args.note_pos_weight], device=device)
    pw_onset = torch.tensor([args.onset_pos_weight], device=device)
    pw_contour = torch.tensor([args.contour_pos_weight], device=device)

    args.out_onnx.parent.mkdir(parents=True, exist_ok=True)
    ckpt = args.out_onnx.with_suffix(".pt")
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for audio, notes, onsets, contours in loader:
            audio = audio.to(device)
            if args.augment_fx:
                audio = apply_fx_augmentation(audio, args.sample_rate)
            l_n, l_o, l_c = model.forward_logits(audio)
            loss = (
                F.binary_cross_entropy_with_logits(
                    l_n, notes.to(device), pos_weight=pw_note
                )
                + 2.0
                * F.binary_cross_entropy_with_logits(
                    l_o, onsets.to(device), pos_weight=pw_onset
                )
                + F.binary_cross_entropy_with_logits(
                    l_c, contours.to(device), pos_weight=pw_contour
                )
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.item())
        sched.step()
        train_loss = total / max(1, len(loader))

        if val_loader is not None:
            model.eval()
            val_total = 0.0
            tp = 0
            fp = 0
            fn = 0
            with torch.no_grad():
                for audio, notes, onsets, contours in val_loader:
                    audio = audio.to(device)
                    notes_d = notes.to(device)
                    onsets_d = onsets.to(device)
                    contours_d = contours.to(device)
                    l_n, l_o, l_c = model.forward_logits(audio)
                    v_loss = (
                        F.binary_cross_entropy_with_logits(
                            l_n, notes_d, pos_weight=pw_note
                        )
                        + 2.0
                        * F.binary_cross_entropy_with_logits(
                            l_o, onsets_d, pos_weight=pw_onset
                        )
                        + F.binary_cross_entropy_with_logits(
                            l_c, contours_d, pos_weight=pw_contour
                        )
                    )
                    val_total += float(v_loss.item()) * audio.shape[0]
                    pred_n = torch.sigmoid(l_n) >= 0.5
                    true_n = notes_d >= 0.5
                    tp += int((pred_n & true_n).sum().item())
                    fp += int((pred_n & ~true_n).sum().item())
                    fn += int((~pred_n & true_n).sum().item())
            val_loss = val_total / max(1, len(val_loader.dataset))
            denom = 2 * tp + fp + fn
            frame_f1 = (2.0 * tp / float(denom)) if denom > 0 else 0.0
            marker = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), ckpt)
                marker = " *"
            print(
                f"epoch {epoch:03d} loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} val_frame_f1={frame_f1:.3f}{marker}"
            )
        else:
            torch.save(model.state_dict(), ckpt)
            print(f"epoch {epoch:03d} loss={train_loss:.4f}")

    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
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

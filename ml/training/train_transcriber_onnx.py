"""Offline PyTorch polyphonic transcriber (MIDI 28..88) with ONNX export.

Covers bass low E1 (MIDI 28) through guitar high E6 (MIDI 88) with frame,
onset, and pitch-contour heads matching Overtone's Basic Pitch style decoder.
"""

from __future__ import annotations

import argparse
import pathlib
from typing import Tuple

import mido
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

MIDI_MIN = 28
MIDI_MAX = 88
NUM_PITCHES = MIDI_MAX - MIDI_MIN + 1  # 61 pitches
CONTOURS_PER_SEMITONE = 3
BASIC_PITCH_WINDOW_SAMPLES = 43844


def midi_to_targets(
    mid_path: pathlib.Path,
    num_frames: int,
    hop_sec: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    notes = np.zeros((num_frames, NUM_PITCHES), dtype=np.float32)
    onsets = np.zeros((num_frames, NUM_PITCHES), dtype=np.float32)
    contours = np.zeros(
        (num_frames, NUM_PITCHES * CONTOURS_PER_SEMITONE), dtype=np.float32
    )
    mid = mido.MidiFile(str(mid_path))
    active: dict[int, float] = {}
    t_sec = 0.0
    for msg in mid:
        t_sec += float(msg.time)
        if msg.type == "note_on" and msg.velocity > 0:
            active[msg.note] = t_sec
        elif msg.type in ("note_off", "note_on") and msg.note in active:
            start = active.pop(msg.note)
            if MIDI_MIN <= msg.note <= MIDI_MAX:
                p = msg.note - MIDI_MIN
                f0 = max(0, min(num_frames - 1, int(round(start / hop_sec))))
                f1 = max(f0 + 1, min(num_frames, int(round(t_sec / hop_sec))))
                notes[f0:f1, p] = 1.0
                onsets[f0, p] = 1.0
                if f0 + 1 < num_frames:
                    onsets[f0 + 1, p] = max(onsets[f0 + 1, p], 0.5)
                contours[f0:f1, p * CONTOURS_PER_SEMITONE + 1] = 1.0
    return notes, onsets, contours


class AudioMidiDataset(Dataset):
    def __init__(self, root: pathlib.Path, sample_rate: int, hop_length: int) -> None:
        self.pairs = [
            (w, w.with_suffix(".mid"))
            for w in sorted(root.rglob("*.wav"))
            if w.with_suffix(".mid").exists()
        ]
        self.sample_rate = sample_rate
        self.hop_length = hop_length

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        wav_path, mid_path = self.pairs[index]
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        if sr != self.sample_rate:
            new_len = max(1, int(round(len(mono) * self.sample_rate / float(sr))))
            mono = np.interp(
                np.linspace(0, len(mono) - 1, new_len), np.arange(len(mono)), mono
            ).astype(np.float32)
        if len(mono) < BASIC_PITCH_WINDOW_SAMPLES:
            mono = np.pad(mono, (0, BASIC_PITCH_WINDOW_SAMPLES - len(mono)))
        else:
            mono = mono[:BASIC_PITCH_WINDOW_SAMPLES]
        n_frames = 1 + BASIC_PITCH_WINDOW_SAMPLES // self.hop_length
        hop_sec = self.hop_length / float(self.sample_rate)
        notes, onsets, contours = midi_to_targets(mid_path, n_frames, hop_sec)
        return (
            torch.from_numpy(mono[:, None]),
            torch.from_numpy(notes),
            torch.from_numpy(onsets),
            torch.from_numpy(contours),
        )


class WideRangeTranscriber(nn.Module):
    def __init__(self, n_fft: int = 2048, hop_length: int = 256) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, (5, 3), padding=(2, 1)),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, (3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 64, (3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
        )
        self.proj = nn.Linear(64, 128)
        self.head_notes = nn.Linear(128, NUM_PITCHES)
        self.head_onsets = nn.Linear(128, NUM_PITCHES)
        self.head_contours = nn.Linear(128, NUM_PITCHES * CONTOURS_PER_SEMITONE)

    def forward(self, audio_bnc: torch.Tensor):
        mono = audio_bnc.squeeze(-1)
        spec = torch.stft(
            mono,
            self.n_fft,
            self.hop_length,
            window=self.window,
            return_complex=True,
        )
        mag = torch.log1p(spec.abs()).unsqueeze(1)  # [B, 1, F, T]
        feat = self.conv(mag).mean(dim=2).transpose(1, 2)  # [B, T, 64]
        h = F.silu(self.proj(feat))
        return (
            torch.sigmoid(self.head_notes(h)),
            torch.sigmoid(self.head_onsets(h)),
            torch.sigmoid(self.head_contours(h)),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--out-onnx", type=pathlib.Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--hop-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    ds = AudioMidiDataset(args.data_root, args.sample_rate, args.hop_length)
    if len(ds) == 0:
        raise SystemExit(f"No wav+mid pairs found under {args.data_root}")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WideRangeTranscriber(hop_length=args.hop_length).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for audio, notes, onsets, contours in loader:
            audio = audio.to(device)
            p_n, p_o, p_c = model(audio)
            loss = (
                F.binary_cross_entropy(p_n, notes.to(device))
                + 2.0 * F.binary_cross_entropy(p_o, onsets.to(device))
                + F.binary_cross_entropy(p_c, contours.to(device))
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
        print(f"epoch {epoch:03d} loss={total / max(1, len(loader)):.4f}")

    model = model.cpu().eval()
    args.out_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, BASIC_PITCH_WINDOW_SAMPLES, 1)
    torch.onnx.export(
        model,
        dummy,
        str(args.out_onnx),
        input_names=["input_2"],
        output_names=["note", "onset", "contour"],
        opset_version=17,
    )
    print(f"Exported ONNX transcriber (MIDI {MIDI_MIN}-{MIDI_MAX}) to {args.out_onnx}")


if __name__ == "__main__":
    main()

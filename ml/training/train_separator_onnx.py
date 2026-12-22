"""Offline PyTorch 4-stem U-Net separator trainer with ONNX export.

Supports MUSDB18-HQ style folders:
  <data_root>/{train,test}/<track_name>/{mixture,vocals,bass,drums,other}.wav
"""

from __future__ import annotations

import argparse
import pathlib
import random
from typing import Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

STEM_NAMES = ("vocals", "bass", "drums", "other")


def compute_sdr_db(ref: torch.Tensor, est: torch.Tensor, eps: float = 1e-8) -> float:
    noise = ref - est
    num = float(torch.sum(ref * ref).item()) + eps
    den = float(torch.sum(noise * noise).item()) + eps
    return float(10.0 * np.log10(num / den))


class StemFolderDataset(Dataset):
    def __init__(
        self,
        root: pathlib.Path,
        sample_rate: int,
        chunk_samples: int,
        augment: bool,
    ) -> None:
        self.tracks = sorted(
            p for p in root.iterdir() if p.is_dir() and (p / "mixture.wav").exists()
        )
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.tracks)

    def _read_stereo(self, path: pathlib.Path) -> np.ndarray:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.T  # [ch, n]
        if audio.shape[0] == 1:
            audio = np.repeat(audio, 2, axis=0)
        elif audio.shape[0] > 2:
            audio = audio[:2]
        if sr != self.sample_rate:
            ratio = self.sample_rate / float(sr)
            new_len = max(1, int(round(audio.shape[1] * ratio)))
            idx = np.linspace(0, audio.shape[1] - 1, new_len)
            audio = np.vstack(
                [np.interp(idx, np.arange(audio.shape[1]), ch) for ch in audio]
            ).astype(np.float32)
        return audio

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tdir = self.tracks[index]
        mix = self._read_stereo(tdir / "mixture.wav")
        stems = [self._read_stereo(tdir / f"{name}.wav") for name in STEM_NAMES]
        length = min([mix.shape[1]] + [s.shape[1] for s in stems])
        if length >= self.chunk_samples:
            start = random.randint(0, length - self.chunk_samples) if self.augment else 0
            end = start + self.chunk_samples
            mix = mix[:, start:end]
            stems = [s[:, start:end] for s in stems]
        else:
            pad = self.chunk_samples - length
            mix = np.pad(mix[:, :length], ((0, 0), (0, pad)))
            stems = [np.pad(s[:, :length], ((0, 0), (0, pad))) for s in stems]
        if self.augment and random.random() < 0.5:
            mix = mix[::-1].copy()
            stems = [s[::-1].copy() for s in stems]
        if self.augment:
            gain = random.uniform(0.7, 1.2)
            mix = mix * gain
            stems = [s * gain for s in stems]
        return torch.from_numpy(mix), torch.from_numpy(np.stack(stems, axis=0))


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.SiLU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpectralUNet4Stem(nn.Module):
    """Waveform-to-4-stem model matching Overtone's [B, 2, T] -> [B, 4, 2, T] ABI."""

    def __init__(self, n_fft: int = 1024, hop_length: int = 256) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))
        self.enc1 = ConvBlock(2, 32)
        self.enc2 = ConvBlock(32, 64)
        self.mid = ConvBlock(64, 128)
        self.dec2 = ConvBlock(192, 64)
        self.dec1 = ConvBlock(96, 32)
        self.head = nn.Conv2d(32, 8, 1)

    def forward(self, mix: torch.Tensor) -> torch.Tensor:
        b, c, t = mix.shape
        spec = torch.stft(
            mix.reshape(b * c, t),
            self.n_fft,
            self.hop_length,
            window=self.window,
            return_complex=True,
        )
        spec = spec.reshape(b, c, spec.shape[-2], spec.shape[-1])
        mag = torch.log1p(spec.abs())
        e1 = self.enc1(mag)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        m = self.mid(F.avg_pool2d(e2, 2))
        d2 = F.interpolate(m, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        masks = torch.sigmoid(self.head(d1)).reshape(b, 4, c, spec.shape[-2], spec.shape[-1])
        out = []
        for s in range(4):
            masked = (spec * masks[:, s]).reshape(b * c, spec.shape[-2], spec.shape[-1])
            wav = torch.istft(
                masked,
                self.n_fft,
                self.hop_length,
                window=self.window,
                length=t,
            )
            out.append(wav.reshape(b, c, t))
        return torch.stack(out, dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--out-onnx", type=pathlib.Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--chunk-sec", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chunk_samples = int(args.sample_rate * args.chunk_sec)
    train_ds = StemFolderDataset(args.data_root / "train", args.sample_rate, chunk_samples, True)
    val_ds = StemFolderDataset(args.data_root / "test", args.sample_rate, chunk_samples, False)
    if len(train_ds) == 0:
        raise SystemExit(f"No tracks found in {args.data_root / 'train'}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False) if len(val_ds) else None

    model = SpectralUNet4Stem().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    best_sdr = -1e9
    args.out_onnx.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for mix, stems in train_loader:
            mix, stems = mix.to(device), stems.to(device)
            pred = model(mix)
            loss = F.l1_loss(pred, stems)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
        sched.step()
        avg_loss = total_loss / max(1, len(train_loader))

        if val_loader is not None:
            model.eval()
            sdrs = []
            with torch.no_grad():
                for mix, stems in val_loader:
                    pred = model(mix.to(device)).cpu()
                    for s in range(4):
                        sdrs.append(compute_sdr_db(stems[0, s], pred[0, s]))
            mean_sdr = float(np.mean(sdrs))
            print(f"epoch {epoch:03d} loss={avg_loss:.4f} val_sdr={mean_sdr:.2f} dB")
            if mean_sdr >= best_sdr:
                best_sdr = mean_sdr
                torch.save(model.state_dict(), args.out_onnx.with_suffix(".pt"))
        else:
            print(f"epoch {epoch:03d} loss={avg_loss:.4f}")
            torch.save(model.state_dict(), args.out_onnx.with_suffix(".pt"))

    ckpt = args.out_onnx.with_suffix(".pt")
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model = model.cpu().eval()
    dummy = torch.zeros(1, 2, chunk_samples)
    torch.onnx.export(
        model,
        dummy,
        str(args.out_onnx),
        input_names=["mixture"],
        output_names=["stems"],
        dynamic_axes={"mixture": {2: "samples"}, "stems": {3: "samples"}},
        opset_version=17,
    )
    print(f"Exported ONNX separator to {args.out_onnx}")


if __name__ == "__main__":
    main()

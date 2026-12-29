"""Offline PyTorch dual-branch 4/6-stem separator trainer with ONNX export.

Matches Overtone's OnnxDemucsSeparator externalized-STFT I/O contract:
  Inputs:
    - time: [B, 2, segment_samples]
    - freq: [B, 4, 2048, num_frames] (L_re, L_im, R_re, R_im; 4096-pt periodic
      Hann STFT, hop 1024, Nyquist bin dropped, default 44100 Hz)
  Output:
    - stems: [B, num_stems, 2, segment_samples]
      4-stem order: [drums, bass, other, vocals]
      6-stem order: [drums, bass, other, vocals, guitar, piano]

Supports MUSDB18-HQ, MUSDB18-7-WAV, or any folder layout matching:
  <root>/{train,test}/<track>/{mixture,drums,bass,other,vocals[,guitar,piano]}.wav
or directly:
  <root>/<track>/{mixture,drums,bass,other,vocals[,guitar,piano]}.wav
"""

from __future__ import annotations

import argparse
import inspect
import math
import pathlib
import random
from contextlib import ExitStack
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

if __package__:
    from .training_audio import (
        accumulation_weight, crop_start, output_frames, read_crop, remix_batch, resolve_splits,
    )
else:
    from training_audio import (
        accumulation_weight, crop_start, output_frames, read_crop, remix_batch, resolve_splits,
    )

try:
    import soundfile as sf
except ImportError:
    sf = None

STEM_NAMES_4 = ("drums", "bass", "other", "vocals")
STEM_NAMES_6 = ("drums", "bass", "other", "vocals", "guitar", "piano")
OPTIONAL_STEMS = frozenset({"guitar", "piano"})

N_FFT = 4096
HOP_LENGTH = 1024
FREQ_BINS = N_FFT // 2  # 2048 (Nyquist dropped)
DEFAULT_SAMPLE_RATE = 44100
DEFAULT_SEGMENT_SAMPLES = 343980


def stem_names_for(num_stems: int) -> Tuple[str, ...]:
    if num_stems == 4:
        return STEM_NAMES_4
    if num_stems == 6:
        return STEM_NAMES_6
    raise ValueError(f"Unsupported --stems {num_stems}; expected 4 or 6")


def stft_num_frames(
    num_samples: int,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> int:
    if num_samples <= n_fft:
        return 1
    return 1 + (num_samples - 1) // hop_length


def compute_external_stft(
    time_bct: torch.Tensor,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> torch.Tensor:
    """Compute non-centered periodic-Hann STFT matching overtone::core::Stft."""
    b, c, t = time_bct.shape
    if c != 2:
        raise ValueError(f"Expected stereo [B, 2, T], got {tuple(time_bct.shape)}")
    num_frames = stft_num_frames(t, n_fft, hop_length)
    needed = (num_frames - 1) * hop_length + n_fft
    padded = F.pad(time_bct, (0, needed - t)) if needed > t else time_bct
    window = torch.hann_window(
        n_fft, periodic=True, device=time_bct.device, dtype=time_bct.dtype
    )
    frames = padded.unfold(dimension=2, size=n_fft, step=hop_length)
    spec = torch.fft.rfft(frames * window, n=n_fft, dim=-1)[..., : n_fft // 2]
    spec = spec.permute(0, 1, 3, 2)  # [B, 2, 2048, F]
    return torch.cat(
        [
            spec[:, 0].real.unsqueeze(1),
            spec[:, 0].imag.unsqueeze(1),
            spec[:, 1].real.unsqueeze(1),
            spec[:, 1].imag.unsqueeze(1),
        ],
        dim=1,
    ).contiguous()


def compute_sdr_db(
    ref: torch.Tensor, est: torch.Tensor, eps: float = 1e-8
) -> Optional[float]:
    num = float(torch.sum(ref * ref).item())
    if num < eps:
        return None
    noise = ref - est
    den = float(torch.sum(noise * noise).item()) + eps
    return float(10.0 * np.log10((num + eps) / den))


def multi_res_stft_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    fft_sizes: Sequence[int] = (512, 1024, 2048),
    log_mag_weight: float = 1.0,
    sc_weight: float = 1.0,
) -> torch.Tensor:
    """Multi-resolution STFT loss: linear mag L1 + log-mag L1 + spectral convergence."""
    pred_f = pred.float()
    target_f = target.float()
    b, s, c, t = pred_f.shape
    pred_flat = pred_f.reshape(b * s * c, t)
    tgt_flat = target_f.reshape(b * s * c, t)
    # The numerical floor inside sqrt gives even digital silence a positive
    # spectral norm. Measure activity before adding it, at the same -80 dBFS
    # boundary as silent_stem_leakage_loss. Keep both L1 terms on quiet stems.
    active = tgt_flat.square().mean(dim=1) > 1e-8
    losses: List[torch.Tensor] = []
    for n_fft in fft_sizes:
        if n_fft <= 0 or n_fft > t:
            continue
        hop = max(1, n_fft // 4)
        win = torch.hann_window(
            n_fft, periodic=True, device=pred_f.device, dtype=torch.float32
        )
        sp = torch.stft(
            pred_flat,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=win,
            center=True,
            normalized=True,
            return_complex=True,
        )
        st = torch.stft(
            tgt_flat,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=win,
            center=True,
            normalized=True,
            return_complex=True,
        )
        p_mag = torch.sqrt(sp.real.square() + sp.imag.square() + 1e-8)
        t_mag = torch.sqrt(st.real.square() + st.imag.square() + 1e-8)
        lin_loss = F.l1_loss(p_mag, t_mag)
        loss_i = lin_loss
        if log_mag_weight > 0.0:
            log_loss = F.l1_loss(
                torch.log(p_mag + 1e-5),
                torch.log(t_mag + 1e-5),
            )
            loss_i = loss_i + log_mag_weight * log_loss
        if sc_weight > 0.0:
            # Branchless per-item spectral convergence ignoring silent targets.
            diff_norm = torch.linalg.vector_norm((t_mag - p_mag).flatten(1), dim=1)
            tgt_norm = torch.linalg.vector_norm(t_mag.flatten(1), dim=1)
            sc_per_item = torch.where(
                active,
                diff_norm / tgt_norm.clamp_min(1e-3),
                torch.zeros_like(tgt_norm),
            )
            sc_loss = sc_per_item.sum() / active.to(p_mag.dtype).sum().clamp_min(1.0)
            loss_i = loss_i + sc_weight * sc_loss
        losses.append(loss_i)
    if not losses:
        return pred_f.new_zeros(())
    return torch.stack(losses).mean()


def si_sdr_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Negative zero-mean scale-invariant SDR averaged over active stereo stems."""
    with torch.amp.autocast(device_type=pred.device.type, enabled=False):
        b, s, c, t = pred.shape
        safe_eps = max(float(eps), 1e-12)
        min_r_pow = max(1e-6, safe_eps)
        p = torch.nan_to_num(pred.float(), nan=0.0, posinf=0.0, neginf=0.0).reshape(
            b * s, c * t
        )
        r = torch.nan_to_num(target.float(), nan=0.0, posinf=0.0, neginf=0.0).reshape(
            b * s, c * t
        )
        p = p - p.mean(dim=-1, keepdim=True)
        r = r - r.mean(dim=-1, keepdim=True)
        r_pow = (r * r).sum(dim=-1)
        active = r_pow > min_r_pow
        r_safe = torch.where(active.unsqueeze(-1), r, torch.zeros_like(r))
        r_pow_safe = torch.where(active, r_pow, torch.ones_like(r_pow))
        alpha = (p * r_safe).sum(dim=-1, keepdim=True) / (
            r_pow_safe.unsqueeze(-1) + safe_eps
        )
        s_target = alpha * r_safe
        e_noise = p - s_target
        target_pow = (s_target * s_target).sum(dim=-1)
        noise_pow = (e_noise * e_noise).sum(dim=-1)
        # Keep inactive rows strictly equal to 1.0/1.0 so log10 and its gradients stay finite.
        target_pow_safe = torch.where(
            active, target_pow + safe_eps, torch.ones_like(target_pow)
        ).clamp_min(safe_eps)
        noise_pow_safe = torch.where(
            active, noise_pow + safe_eps, torch.ones_like(noise_pow)
        ).clamp_min(safe_eps)
        si_sdr = 10.0 * torch.log10(target_pow_safe / noise_pow_safe)
        neg_si_sdr = torch.where(active, -si_sdr, torch.zeros_like(si_sdr))
        return neg_si_sdr.sum() / active.to(p.dtype).sum().clamp_min(1.0)


def silent_stem_leakage_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    silence_rms_thresh: float = 1e-4,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Penalize predicted RMS energy on stems whose ground-truth target is silent."""
    p = pred.float()
    t = target.float()
    tgt_ms = t.square().mean(dim=(-2, -1))
    silent = tgt_ms <= (silence_rms_thresh * silence_rms_thresh)
    pred_rms = torch.sqrt(p.square().mean(dim=(-2, -1)) + eps)
    leaked = torch.where(silent, pred_rms, torch.zeros_like(pred_rms))
    return leaked.sum() / silent.to(p.dtype).sum().clamp_min(1.0)


def list_track_dirs(root: pathlib.Path) -> List[pathlib.Path]:
    return sorted(
        p for p in root.iterdir() if p.is_dir() and (p / "mixture.wav").exists()
    )


def split_tracks(
    tracks: Sequence[pathlib.Path], val_split: float, seed: int
) -> Tuple[List[pathlib.Path], List[pathlib.Path]]:
    ordered = sorted(tracks)
    if val_split <= 0.0 or len(ordered) < 2:
        return ordered, []
    shuffled = list(ordered)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * val_split))))
    val_set = set(shuffled[:n_val])
    return [t for t in ordered if t not in val_set], [t for t in ordered if t in val_set]


class StemFolderDataset(Dataset):
    def __init__(
        self,
        root: Optional[pathlib.Path],
        sample_rate: int,
        chunk_samples: int,
        stem_names: Tuple[str, ...],
        augment: bool,
        tracks: Optional[Sequence[pathlib.Path]] = None,
        crops_per_track: int = 1,
        allow_missing_stems: bool = False,
    ) -> None:
        if tracks is not None:
            self.tracks = list(tracks)
        elif root is not None:
            self.tracks = list_track_dirs(root)
        else:
            self.tracks = []
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.stem_names = stem_names
        self.augment = augment

        self.allow_missing_stems = allow_missing_stems
        self.examples = []
        for track in self.tracks:
            count = crops_per_track
            if not augment:
                if sf is None:
                    raise ImportError("soundfile is required to load WAV datasets")
                n = output_frames(sf.info(track / "mixture.wav"), sample_rate)
                count = min(count, max(1, n // chunk_samples))
            self.examples.extend((track, i, count) for i in range(count))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if sf is None:
            raise ImportError("soundfile is required to load WAV datasets")
        tdir, crop, count = self.examples[index]
        with ExitStack() as stack:
            sources = []
            for name in ("mixture", *self.stem_names):
                path = tdir / f"{name}.wav"
                if not path.is_file():
                    if self.allow_missing_stems and name in OPTIONAL_STEMS:
                        sources.append(None)
                        continue
                    raise FileNotFoundError(
                        f"Missing {path}. Use --stems 4 for four-stem datasets."
                    )
                sources.append(stack.enter_context(sf.SoundFile(path)))
            length = min(
                output_frames(source, self.sample_rate)
                for source in sources if source is not None
            )
            start = crop_start(
                length, self.chunk_samples, crop, count, training=self.augment
            )
            size = min(length, self.chunk_samples)
            audio = np.zeros((len(sources), 2, self.chunk_samples), dtype=np.float32)
            for row, source in enumerate(sources):
                if source is not None:
                    audio[row, :, :size] = read_crop(source, self.sample_rate, start, size)
        return torch.from_numpy(audio[0]), torch.from_numpy(audio[1:])


class SyntheticStemDataset(Dataset):
    """Deterministic multi-source synthetic audio for smoke-testing."""

    def __init__(
        self,
        num_items: int,
        sample_rate: int,
        chunk_samples: int,
        num_stems: int,
        index_offset: int = 0,
    ) -> None:
        self.index_offset = index_offset
        self.num_items = num_items
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.num_stems = num_stems
        self._freqs = (90.0, 110.0, 261.63, 440.0, 329.63, 523.25)

    def __len__(self) -> int:
        return self.num_items

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        index += self.index_offset
        t = np.arange(self.chunk_samples, dtype=np.float32) / float(
            self.sample_rate
        )
        stems: List[np.ndarray] = []
        for s in range(self.num_stems):
            f0 = self._freqs[s % len(self._freqs)] * (1.0 + 0.03 * index)
            phase_l = 0.2 * s
            phase_r = 0.2 * s + 0.35
            amp = 0.12 if s != 0 else 0.15
            if s == 0:
                env = np.exp(-6.0 * (t % 0.5)).astype(np.float32)
            else:
                env = (0.6 + 0.4 * np.sin(2.0 * np.pi * (0.5 + 0.2 * s) * t)).astype(
                    np.float32
                )
            left = amp * env * np.sin(2.0 * np.pi * f0 * t + phase_l)
            right = amp * env * np.sin(2.0 * np.pi * f0 * t + phase_r)
            stems.append(np.stack([left, right], axis=0).astype(np.float32))
        stacked = np.stack(stems, axis=0)
        mix = stacked.sum(axis=0)
        return torch.from_numpy(mix), torch.from_numpy(stacked)


class TimeEncBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        # k=8, s=4, p=4 maps L -> floor(L/4) + 1 so matching ConvTranspose1d
        # (output_padding=3) always covers skip length with zero phase shift.
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=8, stride=4, padding=4),
            nn.BatchNorm1d(c_out),
            nn.SiLU(),
            nn.Conv1d(c_out, c_out, kernel_size=3, padding=1),
            nn.BatchNorm1d(c_out),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TimeDecBlock(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose1d(
            c_in, c_out, kernel_size=8, stride=4, padding=4, output_padding=3
        )
        self.refine = nn.Sequential(
            nn.BatchNorm1d(c_out + c_skip),
            nn.SiLU(),
            nn.Conv1d(c_out + c_skip, c_out, kernel_size=3, padding=1),
            nn.BatchNorm1d(c_out),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        y = self.up(x)
        y = y[:, :, : skip.shape[-1]]
        return self.refine(torch.cat([y, skip], dim=1))


class SpectralMaskEncoder(nn.Module):
    """Opset-17-safe encoder over real/imag STFT bins with learned 2D masking."""

    def __init__(self, c_out: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=(5, 3), stride=(4, 1), padding=(2, 1)),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.mask_2d = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.enc = nn.Sequential(
            nn.Conv2d(32, 48, kernel_size=(5, 3), stride=(4, 1), padding=(2, 1)),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=(5, 3), stride=(4, 1), padding=(2, 1)),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=(5, 3), stride=(4, 1), padding=(2, 1)),
            nn.BatchNorm2d(64),
            nn.SiLU(),
        )
        # 2048 / 4^4 = 8 frequency sub-bands preserved before linear projection.
        self.band_proj = nn.Conv1d(64 * 8, c_out, kernel_size=1)
        self.band_norm = nn.BatchNorm1d(c_out)

    def forward(self, freq: torch.Tensor) -> torch.Tensor:
        l_re = freq[:, 0:1]
        l_im = freq[:, 1:2]
        r_re = freq[:, 2:3]
        r_im = freq[:, 3:4]
        l_mag = torch.sqrt(l_re * l_re + l_im * l_im + 1e-8)
        r_mag = torch.sqrt(r_re * r_re + r_im * r_im + 1e-8)
        spec_in = torch.cat(
            [
                torch.log1p(l_mag),
                torch.log1p(r_mag),
                l_re / l_mag,
                l_im / l_mag,
                r_re / r_mag,
                r_im / r_mag,
            ],
            dim=1,
        )
        s1 = self.stem(spec_in)
        s1 = s1 * torch.sigmoid(self.mask_2d(s1))
        feat = self.enc(s1)  # [B, 64, 8, F]
        b = feat.shape[0]
        feat_flat = feat.reshape(b, 64 * 8, -1)
        return F.silu(self.band_norm(self.band_proj(feat_flat)))


def build_sinusoidal_pos_encoding(dim: int, max_len: int = 8192) -> torch.Tensor:
    """Precompute opset-17-safe sinusoidal positional encoding [1, dim, max_len]."""
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    half = dim // 2
    div = torch.exp(
        torch.arange(half, dtype=torch.float32) * (-math.log(10000.0) / max(1, half))
    )
    pe = torch.zeros(max_len, dim, dtype=torch.float32)
    pe[:, 0 : 2 * half : 2] = torch.sin(pos * div)
    pe[:, 1 : 2 * half : 2] = torch.cos(pos * div)
    return pe.transpose(0, 1).unsqueeze(0).contiguous()


class DualBranchSeparator(nn.Module):
    """Externalized-STFT dual-branch separator for ONNX opset 17 export."""

    def __init__(
        self,
        num_stems: int = 4,
        base_channels: int = 24,
        residual_mode: str = "other",
        use_pos_encoding: bool = False,
        max_pos_len: int = 8192,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if residual_mode not in ("other", "uniform"):
            raise ValueError(
                f"Unsupported residual_mode={residual_mode!r}; expected 'other' or 'uniform'"
            )
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")
        self.num_stems = num_stems
        self.residual_mode = residual_mode
        self.use_pos_encoding = bool(use_pos_encoding)
        self.dropout_p = float(dropout)
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 3
        c4 = base_channels * 4
        cm = base_channels * 4

        self.enc1 = TimeEncBlock(2, c1)
        self.enc2 = TimeEncBlock(c1, c2)
        self.enc3 = TimeEncBlock(c2, c3)
        self.enc4 = TimeEncBlock(c3, c4)
        self.mid = TimeEncBlock(c4, cm)

        self.spec_enc = SpectralMaskEncoder(cm)
        self.attn_dim = cm
        if self.use_pos_encoding:
            self.register_buffer(
                "pos_pe",
                build_sinusoidal_pos_encoding(cm, max_len=max_pos_len),
                persistent=False,
            )
        self.q_proj = nn.Conv1d(cm, cm, kernel_size=1)
        self.k_proj = nn.Conv1d(cm, cm, kernel_size=1)
        self.v_proj = nn.Conv1d(cm, cm, kernel_size=1)
        self.spec_gate = nn.Conv1d(cm, cm, kernel_size=1)
        self.fuse_norm = nn.BatchNorm1d(cm)

        self.dec4 = TimeDecBlock(cm, c4, c4)
        self.dec3 = TimeDecBlock(c4, c3, c3)
        self.dec2 = TimeDecBlock(c3, c2, c2)
        self.dec1 = TimeDecBlock(c2, c1, c1)

        self.up_out = nn.ConvTranspose1d(
            c1, c1, kernel_size=8, stride=4, padding=4, output_padding=3
        )
        self.out_refine = nn.Sequential(
            nn.BatchNorm1d(c1 + 2),
            nn.SiLU(),
            nn.Conv1d(c1 + 2, c1, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.mask_head = nn.Conv1d(c1, num_stems * 2, kernel_size=1)
        self.residual_head = nn.Conv1d(c1, num_stems * 2, kernel_size=1)
        self.residual_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

        if residual_mode == "other":
            # Assign mix - sum(stems) solely to "other" (index 2) so silent/absent
            # stems do not inherit residual noise, matching C++ OnnxDemucsSeparator.
            res_w = torch.zeros(1, num_stems, 1, 1, dtype=torch.float32)
            res_w[0, 2, 0, 0] = 1.0
        else:
            res_w = torch.full(
                (1, num_stems, 1, 1), 1.0 / float(num_stems), dtype=torch.float32
            )
        self.register_buffer("residual_weights", res_w, persistent=False)

    def forward(self, time: torch.Tensor, freq: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(time)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        m = self.mid(e4)  # [B, cm, L_m]

        spec_ctx = self.spec_enc(freq)  # [B, cm, F]
        m_attn = m
        s_attn = spec_ctx
        if self.use_pos_encoding:
            m_attn = m_attn + self.pos_pe[:, :, : m_attn.shape[-1]].to(dtype=m_attn.dtype)
            s_attn = s_attn + self.pos_pe[:, :, : s_attn.shape[-1]].to(dtype=s_attn.dtype)
        q = self.q_proj(m_attn).transpose(1, 2)  # [B, L_m, cm]
        k = self.k_proj(s_attn)  # [B, cm, F]
        v = self.v_proj(s_attn).transpose(1, 2)  # [B, F, cm]
        scale = float(self.attn_dim) ** -0.5
        attn = torch.softmax(torch.matmul(q, k) * scale, dim=-1)
        cross = torch.matmul(attn, v).transpose(1, 2)  # [B, cm, L_m]
        gate = torch.sigmoid(self.spec_gate(cross))
        m = F.silu(self.fuse_norm(m * gate + cross))
        if self.dropout_p > 0.0 and self.training:
            m = F.dropout(m, p=self.dropout_p, training=True)

        d4 = self.dec4(m, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        up = self.up_out(d1)[:, :, : time.shape[-1]]
        feat = self.out_refine(torch.cat([up, time], dim=1))
        if self.dropout_p > 0.0 and self.training:
            feat = F.dropout(feat, p=self.dropout_p, training=True)
        b = time.shape[0]
        masks = torch.sigmoid(self.mask_head(feat)).reshape(
            b, self.num_stems, 2, -1
        )
        residual = torch.tanh(self.residual_head(feat)).reshape(
            b, self.num_stems, 2, -1
        )
        estimate = masks * time.unsqueeze(1) + self.residual_scale * residual
        # Mixture consistency projection onto sum(stems) == mix.
        error = time.unsqueeze(1) - estimate.sum(dim=1, keepdim=True)
        return estimate + error * self.residual_weights.to(dtype=estimate.dtype)


def export_and_verify(
    model: DualBranchSeparator,
    out_onnx: pathlib.Path,
    segment_samples: int,
    num_stems: int,
) -> None:
    model = model.cpu().eval()
    num_frames = stft_num_frames(segment_samples, N_FFT, HOP_LENGTH)
    dummy_time = torch.zeros(1, 2, segment_samples, dtype=torch.float32)
    dummy_freq = torch.zeros(1, 4, FREQ_BINS, num_frames, dtype=torch.float32)

    export_kwargs = dict(
        input_names=["time", "freq"],
        output_names=["stems"],
        dynamic_axes={
            "time": {0: "batch", 2: "samples"},
            "freq": {0: "batch", 3: "frames"},
            "stems": {0: "batch", 3: "samples"},
        },
        opset_version=17,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, (dummy_time, dummy_freq), str(out_onnx), **export_kwargs)

    import onnx
    import onnxruntime as ort

    graph = onnx.load(str(out_onnx))
    onnx.checker.check_model(graph)

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    alt_samples = max(N_FFT, segment_samples // 2 + 137)
    if alt_samples == segment_samples:
        alt_samples = segment_samples + 137
    test_cases = [(1, segment_samples), (1, alt_samples)]
    rng = np.random.default_rng(0)
    for batch, n_samples in test_cases:
        n_frames = stft_num_frames(n_samples, N_FFT, HOP_LENGTH)
        time_np = rng.normal(0.0, 0.1, size=(batch, 2, n_samples)).astype(
            np.float32
        )
        freq_np = compute_external_stft(torch.from_numpy(time_np)).numpy()
        assert freq_np.shape == (batch, 4, FREQ_BINS, n_frames)
        outputs = sess.run(["stems"], {"time": time_np, "freq": freq_np})
        if len(outputs) != 1:
            raise RuntimeError(f"Expected 1 ONNX output, got {len(outputs)}")
        stems = outputs[0]
        expected_shape = (batch, num_stems, 2, n_samples)
        if stems.shape != expected_shape:
            raise RuntimeError(
                f"ONNX output shape mismatch: got {stems.shape}, expected {expected_shape}"
            )
        if not np.isfinite(stems).all():
            raise RuntimeError(
                f"ONNX output contains non-finite values for shape {expected_shape}"
            )
        np.testing.assert_allclose(stems.sum(axis=1), time_np, atol=1e-5, rtol=1e-5)
        with torch.no_grad():
            expected = model(torch.from_numpy(time_np), torch.from_numpy(freq_np)).numpy()
        np.testing.assert_allclose(stems, expected, atol=1e-4, rtol=1e-3)
        print(f"Verified ORT inference: time={time_np.shape} freq={freq_np.shape} -> stems={stems.shape}")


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


def load_separator_checkpoint_weights(
    model: DualBranchSeparator,
    ckpt_path: pathlib.Path,
    device: torch.device,
    *,
    num_stems: int,
    base_channels: int,
    residual_mode: str,
    use_pos_encoding: bool,
) -> Any:
    """Load model weights from a ``.pt`` state_dict or ``.last.pt`` dict after config checks."""
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(payload, dict) and "model" in payload:
        ckpt_stems = payload.get("num_stems")
        ckpt_ch = payload.get("base_channels")
        ckpt_mode = payload.get("residual_mode")
        ckpt_pe = payload.get("use_pos_encoding")
        if ckpt_stems is not None and int(ckpt_stems) != num_stems:
            raise SystemExit(
                f"Checkpoint stems mismatch: got {ckpt_stems}, expected {num_stems}"
            )
        if ckpt_ch is not None and int(ckpt_ch) != base_channels:
            raise SystemExit(
                f"Checkpoint base_channels mismatch: got {ckpt_ch}, expected {base_channels}"
            )
        if ckpt_mode is not None and str(ckpt_mode) != residual_mode:
            raise SystemExit(
                f"Checkpoint residual_mode mismatch: got {ckpt_mode}, expected {residual_mode}"
            )
        if ckpt_pe is not None and bool(ckpt_pe) != bool(use_pos_encoding):
            raise SystemExit(
                f"Checkpoint use_pos_encoding mismatch: got {ckpt_pe}, expected {use_pos_encoding}"
            )
        model.load_state_dict(payload["model"])
    else:
        model.load_state_dict(payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and export an externalized-STFT 4- or 6-stem ONNX separator."
    )
    parser.add_argument("--data-root", type=pathlib.Path, default=None)
    parser.add_argument("--out-onnx", type=pathlib.Path, required=True)
    parser.add_argument("--stems", type=int, choices=(4, 6), default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--crops-per-track", type=int, default=4,
        help="Random segments per training track per epoch.",
    )
    parser.add_argument(
        "--val-crops", type=int, default=3,
        help="Maximum number of evenly spaced validation segments per track.",
    )
    parser.add_argument(
        "--remix-probability", type=float, default=0.75,
        help="Probability of varying source levels, missing parts and batch combinations.",
    )
    parser.add_argument(
        "--allow-missing-stems", action="store_true",
        help="Only for recordings where missing guitar or piano is truly silent.",
    )
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--segment-samples", type=int, default=DEFAULT_SEGMENT_SAMPLES)
    parser.add_argument("--chunk-sec", type=float, default=None)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument(
        "--residual-mode",
        choices=("other", "uniform"),
        default="other",
        help="Assign mixture residual solely to 'other' (default) or uniformly.",
    )
    parser.add_argument(
        "--use-pos-encoding",
        action="store_true",
        help="Add sinusoidal positional encoding before time-frequency cross-attention.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay (default: 1e-4).",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="Training-only dropout applied in bottleneck and output refine when > 0 (default: 0.0).",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=0,
        help="Number of linear LR warmup epochs before cosine decay (default: 0).",
    )
    parser.add_argument(
        "--lambda-spec",
        type=float,
        default=0.5,
        help="Weight on multi-resolution STFT loss (0 disables).",
    )
    parser.add_argument(
        "--stft-log-weight",
        type=float,
        default=1.0,
        help="Weight on log-magnitude L1 inside multi_res_stft_loss.",
    )
    parser.add_argument(
        "--stft-sc-weight",
        type=float,
        default=1.0,
        help="Weight on spectral convergence inside multi_res_stft_loss.",
    )
    parser.add_argument(
        "--lambda-sisdr",
        type=float,
        default=0.0,
        help="Weight on negative SI-SDR loss over active stems (0 disables).",
    )
    parser.add_argument(
        "--lambda-silence",
        type=float,
        default=0.0,
        help="Weight on silent-stem RMS leakage penalty (0 disables).",
    )
    parser.add_argument(
        "--spec-ffts",
        type=int,
        nargs="+",
        default=[512, 1024, 2048],
        help="FFT sizes for training-only multi-resolution STFT loss.",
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
        "--save-every",
        type=int,
        default=0,
        help="Save an extra epoch snapshot every N epochs (0 disables; .last.pt always updates).",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.15,
        help="Deterministic holdout fraction when no explicit validation folder exists.",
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run a self-contained synthetic training + export + ORT check.",
    )
    args = parser.parse_args()

    if not args.synthetic_smoke and args.data_root is None:
        parser.error("--data-root is required unless --synthetic-smoke is set")
    if args.init_weights is not None and args.resume is not None:
        parser.error("--init-weights and --resume are mutually exclusive")
    if min(args.crops_per_track, args.val_crops, args.epochs, args.batch_size, args.sample_rate) < 1:
        parser.error("Epochs, batch size, sample rate and crop counts must be positive")
    if args.num_workers < 0 or args.grad_accum < 1 or args.save_every < 0:
        parser.error("--num-workers >= 0, --grad-accum >= 1, and --save-every >= 0 required")
    if args.warmup_epochs < 0:
        parser.error("--warmup-epochs must be >= 0")
    if args.weight_decay < 0.0:
        parser.error("--weight-decay must be >= 0.0")
    if not (0.0 <= args.dropout < 1.0):
        parser.error("--dropout must be in [0.0, 1.0)")
    if not 0 <= args.remix_probability <= 1:
        parser.error("--remix-probability must be between 0 and 1")
    if (
        args.lambda_spec < 0.0
        or args.stft_log_weight < 0.0
        or args.stft_sc_weight < 0.0
        or args.lambda_sisdr < 0.0
        or args.lambda_silence < 0.0
    ):
        parser.error("Loss weights must be non-negative")
    if not (0.0 <= args.val_split < 1.0):
        parser.error("--val-split must be in [0.0, 1.0)")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    stem_names = stem_names_for(args.stems)
    chunk_samples = (
        int(round(args.sample_rate * args.chunk_sec))
        if args.chunk_sec is not None
        else args.segment_samples
    )
    if chunk_samples <= 0:
        raise SystemExit("chunk_samples / --segment-samples must be positive")

    if args.synthetic_smoke:
        smoke_len = min(chunk_samples, 16384)
        train_ds: Dataset = SyntheticStemDataset(
            num_items=max(2, args.batch_size),
            sample_rate=args.sample_rate,
            chunk_samples=smoke_len,
            num_stems=args.stems,
        )
        val_ds: Optional[Dataset] = SyntheticStemDataset(
            num_items=1,
            index_offset=max(2, args.batch_size),
            sample_rate=args.sample_rate,
            chunk_samples=smoke_len,
            num_stems=args.stems,
        )
        epochs = min(args.epochs, 2)
        export_samples = smoke_len
    else:
        assert args.data_root is not None
        train_dir, val_dir = resolve_splits(args.data_root)
        if val_dir is not None:
            train_tracks = list_track_dirs(train_dir)
            val_tracks = list_track_dirs(val_dir)
            if not val_tracks:
                raise SystemExit(f"Empty validation split in {val_dir}")
            train_ids = {track.name.casefold() for track in train_tracks}
            if any(track.name.casefold() in train_ids for track in val_tracks):
                raise SystemExit("Overlapping track names in train and validation folders")
            split_desc = f"explicit ({val_dir.name})"
        else:
            all_tracks = list_track_dirs(train_dir)
            train_tracks, val_tracks = split_tracks(
                all_tracks, args.val_split, args.seed
            )
            split_desc = f"val_split={args.val_split:.2f}"
        if not train_tracks:
            raise SystemExit(f"No tracks containing mixture.wav found in {train_dir}")
        train_ds = StemFolderDataset(
            None,
            args.sample_rate,
            chunk_samples,
            stem_names,
            augment=True,
            tracks=train_tracks,
            crops_per_track=args.crops_per_track,
            allow_missing_stems=args.allow_missing_stems,
        )
        val_ds = (
            StemFolderDataset(
                None,
                args.sample_rate,
                chunk_samples,
                stem_names,
                augment=False,
                tracks=val_tracks,
                crops_per_track=args.val_crops,
                allow_missing_stems=args.allow_missing_stems,
            )
            if val_tracks
            else None
        )
        print(
            f"Loaded {len(train_tracks) + len(val_tracks)} tracks ({split_desc}): "
            f"train={len(train_tracks)} val={len(val_tracks)} "
            f"training_crops={len(train_ds)} validation_crops={len(val_ds) if val_ds else 0}"
        )
        epochs = args.epochs
        export_samples = chunk_samples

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
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
            persistent_workers=(args.num_workers > 0),
        )
        if val_ds is not None and len(val_ds) > 0
        else None
    )

    model = DualBranchSeparator(
        num_stems=args.stems,
        base_channels=args.base_channels,
        residual_mode=args.residual_mode,
        use_pos_encoding=args.use_pos_encoding,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = build_lr_scheduler(opt, epochs=epochs, warmup_epochs=args.warmup_epochs)

    start_epoch = 0
    best_sdr = -1e9
    best_weights = None
    if args.init_weights is not None:
        load_separator_checkpoint_weights(
            model,
            args.init_weights,
            device,
            num_stems=args.stems,
            base_channels=args.base_channels,
            residual_mode=args.residual_mode,
            use_pos_encoding=args.use_pos_encoding,
        )
        print(
            f"Initialized model weights from {args.init_weights} "
            f"(warm-start fine-tuning, fresh optimizer/schedule at epoch 0)"
        )
    elif args.resume is not None:
        payload = load_separator_checkpoint_weights(
            model,
            args.resume,
            device,
            num_stems=args.stems,
            base_channels=args.base_channels,
            residual_mode=args.residual_mode,
            use_pos_encoding=args.use_pos_encoding,
        )
        if isinstance(payload, dict) and "model" in payload:
            if "optimizer" in payload:
                opt.load_state_dict(payload["optimizer"])
            if "scheduler" in payload:
                sched.load_state_dict(payload["scheduler"])
            if scaler is not None and "scaler" in payload and payload["scaler"] is not None:
                scaler.load_state_dict(payload["scaler"])
            start_epoch = int(payload.get("epoch", 0))
            # Older checkpoints used a different split and SDR average. Never
            # select unrelated weights left at the new output path.
            candidate = args.resume.with_name(args.resume.name.removesuffix(".last.pt") + ".pt")
            if (payload.get("selection") == "macro_stem_v1"
                    and args.resume.name.endswith(".last.pt") and candidate.is_file()):
                best_weights = candidate
                best_sdr = float(payload["best_sdr"])
            print(
                f"Resumed checkpoint {args.resume} at epoch {start_epoch} "
                f"(best_sdr={best_sdr:.2f} dB)"
            )
        else:
            print(f"Loaded model weights from {args.resume} (starting fresh schedule)")

    args.out_onnx.parent.mkdir(parents=True, exist_ok=True)
    ckpt = args.out_onnx.with_suffix(".pt")
    last_ckpt = args.out_onnx.with_suffix(".last.pt")
    if start_epoch >= epochs:
        print(f"Checkpoint already at epoch {start_epoch} >= target {epochs}; exporting.")
    for epoch in range(start_epoch + 1, epochs + 1):
        model.train()
        remix_rng = np.random.default_rng([args.seed, epoch])
        total_loss = 0.0
        total_l1 = 0.0
        total_spec = 0.0
        total_sisdr = 0.0
        total_sil = 0.0
        opt.zero_grad(set_to_none=True)
        num_batches = len(train_loader)
        for batch_idx, (mix, stems) in enumerate(train_loader):
            if remix_rng.random() < args.remix_probability:
                mixed, targets = remix_batch(stems.numpy(), remix_rng)
                mix, stems = torch.from_numpy(mixed), torch.from_numpy(targets)
            mix = mix.to(device, non_blocking=pin_mem)
            stems = stems.to(device, non_blocking=pin_mem)
            freq = compute_external_stft(mix, N_FFT, HOP_LENGTH)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pred = model(mix, freq)
            pred_f = pred.float()
            stems_f = stems.float()
            l1_loss = F.l1_loss(pred_f, stems_f)
            loss = l1_loss
            if args.lambda_spec > 0.0:
                spec_loss = multi_res_stft_loss(
                    pred_f,
                    stems_f,
                    args.spec_ffts,
                    log_mag_weight=args.stft_log_weight,
                    sc_weight=args.stft_sc_weight,
                )
                loss = loss + args.lambda_spec * spec_loss
            else:
                spec_loss = pred_f.new_zeros(())
            if args.lambda_sisdr > 0.0:
                s_loss = si_sdr_loss(pred_f, stems_f)
                loss = loss + args.lambda_sisdr * s_loss
            else:
                s_loss = pred_f.new_zeros(())
            if args.lambda_silence > 0.0:
                sil_loss = silent_stem_leakage_loss(pred_f, stems_f)
                loss = loss + args.lambda_silence * sil_loss
            else:
                sil_loss = pred_f.new_zeros(())

            loss_scaled = loss * accumulation_weight(
                batch_idx, args.batch_size, len(train_ds), args.grad_accum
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

            total_loss += float(loss.detach().item())
            total_l1 += float(l1_loss.detach().item())
            total_spec += float(spec_loss.detach().item())
            total_sisdr += float(s_loss.detach().item())
            total_sil += float(sil_loss.detach().item())
        sched.step()
        steps = max(1, num_batches)
        avg_loss = total_loss / steps
        parts = [f"l1={total_l1 / steps:.4f}"]
        if args.lambda_spec > 0.0:
            parts.append(f"spec={total_spec / steps:.4f}")
        if args.lambda_sisdr > 0.0:
            parts.append(f"sisdr={total_sisdr / steps:.3f}")
        if args.lambda_silence > 0.0:
            parts.append(f"sil={total_sil / steps:.4f}")
        loss_msg = (
            f"epoch {epoch:03d} loss={avg_loss:.4f} ({' '.join(parts)})"
            if len(parts) > 1
            else f"epoch {epoch:03d} loss={avg_loss:.4f}"
        )
        if val_loader is not None:
            model.eval()
            per_stem: List[List[float]] = [[] for _ in stem_names]
            silent_energy = 0.0
            silent_samples = 0
            with torch.no_grad():
                for mix, stems in val_loader:
                    mix_d = mix.to(device, non_blocking=pin_mem)
                    freq_d = compute_external_stft(mix_d, N_FFT, HOP_LENGTH)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        pred = model(mix_d, freq_d)
                    pred = pred.float().cpu()
                    for s in range(args.stems):
                        sdr = compute_sdr_db(stems[0, s], pred[0, s])
                        if sdr is not None:
                            per_stem[s].append(sdr)
                        else:
                            silent_energy += float(pred[0, s].square().sum().item())
                            silent_samples += pred[0, s].numel()
            # Give a less frequent instrument the same weight as a common one.
            scores = {
                name: float(np.mean(values))
                for name, values in zip(stem_names, per_stem) if values
            }
            if scores:
                mean_sdr = float(np.mean(list(scores.values())))
                marker = ""
                if mean_sdr >= best_sdr:
                    best_sdr = mean_sdr
                    torch.save(model.state_dict(), ckpt)
                    best_weights = ckpt
                    marker = " *"
                details = " ".join(f"{k}={v:.2f}" for k, v in scores.items())
                if silent_samples:
                    leakage = 10 * np.log10(max(1e-12, silent_energy / silent_samples))
                    details += f" silent_leakage={leakage:.2f} dBFS"
                print(f"{loss_msg} val_sdr={mean_sdr:.2f} dB{marker} {details}")
            else:
                print(loss_msg)
                torch.save(model.state_dict(), ckpt)
                best_weights = ckpt
        else:
            print(loss_msg)
            torch.save(model.state_dict(), ckpt)
            best_weights = ckpt

        state_payload = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict() if (use_scaler and scaler is not None) else None,
            "epoch": epoch,
            "best_sdr": best_sdr,
            "selection": "macro_stem_v1",
            "num_stems": args.stems,
            "base_channels": args.base_channels,
            "residual_mode": args.residual_mode,
            "use_pos_encoding": args.use_pos_encoding,
            "dropout": args.dropout,
        }
        torch.save(state_payload, last_ckpt)
        if args.save_every > 0 and epoch % args.save_every == 0:
            snap_ckpt = args.out_onnx.with_name(
                f"{args.out_onnx.stem}.epoch{epoch:03d}.pt"
            )
            torch.save(state_payload, snap_ckpt)

    if best_weights is not None:
        model.load_state_dict(torch.load(best_weights, map_location="cpu", weights_only=True))

    export_and_verify(model, args.out_onnx, export_samples, args.stems)
    print(
        f"Exported {args.stems}-stem ONNX separator {list(stem_names)} "
        f"to {args.out_onnx}"
    )


if __name__ == "__main__":
    main()

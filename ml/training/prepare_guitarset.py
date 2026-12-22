"""Download/extract helper and JAMS-to-WAV+MIDI converter for GuitarSet.

Dataset: GuitarSet (Xi, Bittner, Pauwels, Ye, and Bello, ISMIR 2018)
Official URL: https://zenodo.org/records/3371780 (DOI: 10.5281/zenodo.3371780)
License: CC-BY-4.0 (Creative Commons Attribution 4.0 International)
Approximate archive sizes:
  - annotation.zip                 39.1 MB
  - audio_mono-mic.zip            656.9 MB
  - audio_mono-pickup_mix.zip     683.1 MB
  - audio_hex-pickup_original.zip   3.2 GB
  - audio_hex-pickup_debleeded.zip  3.6 GB
Total: ~8.2 GB (~696 MB for annotation.zip + audio_mono-mic.zip).

Downloads are strictly opt-in via `--download`. Conversion uses stdlib `json`
and writes Standard MIDI Files via `mido` when installed (or a pure-Python
SMF Format 0 fallback), without requiring the `jams` package.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request
import wave
import zipfile

try:
    import mido as _mido
except ImportError:
    _mido = None

try:
    import soundfile as _sf
except ImportError:
    _sf = None

ZENODO_RECORD_ID = "3371780"
ZENODO_URL = f"https://zenodo.org/records/{ZENODO_RECORD_ID}"
DOI = f"10.5281/zenodo.{ZENODO_RECORD_ID}"
LICENSE = "CC-BY-4.0"

DATASET_FILES: Dict[str, str] = {
    "annotation.zip": "39.1 MB",
    "audio_mono-mic.zip": "656.9 MB",
    "audio_mono-pickup_mix.zip": "683.1 MB",
    "audio_hex-pickup_original.zip": "3.2 GB",
    "audio_hex-pickup_debleeded.zip": "3.6 GB",
}

AUDIO_SUFFIX_MAP: Dict[str, Tuple[str, ...]] = {
    "mic": ("_mic.wav", ".wav"),
    "mix": ("_mix.wav", ".wav"),
    "hex": ("_hex.wav", ".wav"),
    "hex_cln": ("_hex_cln.wav", ".wav"),
    "auto": ("_mic.wav", "_mix.wav", "_hex_cln.wav", "_hex.wav", ".wav"),
}


def download_archives(raw_dir: pathlib.Path, filenames: Sequence[str]) -> List[pathlib.Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    saved: List[pathlib.Path] = []
    for name in filenames:
        if name not in DATASET_FILES:
            raise ValueError(f"Unknown GuitarSet archive '{name}'. Valid: {sorted(DATASET_FILES)}")
        dest = raw_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"Skipping existing {dest}")
            saved.append(dest)
            continue
        url = f"{ZENODO_URL}/files/{name}?download=1"
        print(f"Downloading {name} ({DATASET_FILES[name]}) from {url} ...")

        def _progress(blocks: int, block_size: int, total: int) -> None:
            if total > 0 and blocks % 256 == 0:
                pct = min(100.0, 100.0 * blocks * block_size / float(total))
                print(f"  {name}: {pct:5.1f}%", end="\r", flush=True)

        urllib.request.urlretrieve(url, str(dest), reporthook=_progress)
        print(f"  {name}: done ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
        saved.append(dest)
    return saved


def extract_archives(raw_dir: pathlib.Path, archives: Sequence[pathlib.Path]) -> None:
    target_root = raw_dir.resolve()
    for arc in archives:
        if not arc.exists():
            continue
        out_dir = raw_dir / arc.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {arc.name} -> {out_dir}")
        with zipfile.ZipFile(arc, "r") as zf:
            for member in zf.infolist():
                dest = (out_dir / member.filename).resolve()
                if not str(dest).startswith(str(target_root)):
                    raise ValueError(f"Unsafe zip member path in {arc.name}: {member.filename}")
            zf.extractall(out_dir)


def _extract_note_pitch(value: Any) -> Optional[int]:
    if isinstance(value, (int, float)):
        pitch = int(round(float(value)))
    elif isinstance(value, dict) and "midi" in value:
        pitch = int(round(float(value["midi"])))
    else:
        return None
    return pitch if 0 <= pitch <= 127 else None


def parse_jams_notes_and_bpm(
    jams_path: pathlib.Path, min_confidence: float = 0.0
) -> Tuple[List[Tuple[float, float, int, float]], float]:
    """Extract (onset_sec, offset_sec, midi_pitch, confidence) and tempo BPM from JAMS."""
    doc = json.loads(jams_path.read_text(encoding="utf-8"))
    notes: List[Tuple[float, float, int, float]] = []
    bpm: Optional[float] = None

    for ann in doc.get("annotations", []):
        ns = ann.get("namespace", "")
        if ns == "note_midi":
            for obs in ann.get("data", []):
                onset = float(obs.get("time", 0.0))
                dur = float(obs.get("duration", 0.0))
                conf = float(obs.get("confidence", 1.0) if obs.get("confidence") is not None else 1.0)
                if dur <= 0.0 or onset < 0.0 or conf < min_confidence:
                    continue
                pitch = _extract_note_pitch(obs.get("value"))
                if pitch is not None:
                    notes.append((onset, onset + dur, pitch, conf))
        elif ns == "tempo" and bpm is None:
            data = ann.get("data", [])
            if data:
                val = data[0].get("value")
                if isinstance(val, (int, float)) and val > 0:
                    bpm = float(val)

    notes.sort(key=lambda item: (item[0], item[2], item[1]))
    return notes, (bpm if bpm is not None else 120.0)


def _encode_vlq(value: int) -> bytes:
    v = max(0, int(value))
    out = [v & 0x7F]
    v >>= 7
    while v:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    return bytes(reversed(out))


def write_midi_file(
    out_mid: pathlib.Path,
    notes: Sequence[Tuple[float, float, int, float]],
    bpm: float = 120.0,
    ticks_per_quarter: int = 480,
) -> None:
    safe_bpm = bpm if (math.isfinite(bpm) and bpm > 0.0) else 120.0
    out_mid.parent.mkdir(parents=True, exist_ok=True)

    if _mido is not None:
        mid = _mido.MidiFile(type=0, ticks_per_beat=ticks_per_quarter)
        track = _mido.MidiTrack()
        mid.tracks.append(track)
        track.append(_mido.MetaMessage("set_tempo", tempo=_mido.bpm2tempo(safe_bpm), time=0))
        tps = (safe_bpm / 60.0) * float(ticks_per_quarter)
        events: List[Tuple[int, int, str, int, int]] = []
        for onset, offset, pitch, conf in notes:
            if offset <= onset:
                continue
            vel = max(1, min(127, int(round(max(0.2, min(1.0, conf)) * 110.0))))
            t0 = max(0, int(round(onset * tps)))
            t1 = max(t0 + 1, int(round(offset * tps)))
            events.append((t0, 2, "note_on", pitch, vel))
            events.append((t1, 1, "note_off", pitch, 0))
        events.sort(key=lambda e: (e[0], e[1]))
        prev = 0
        for tick, _, kind, pitch, vel in events:
            track.append(_mido.Message(kind, note=pitch, velocity=vel, time=tick - prev))
            prev = tick
        mid.save(str(out_mid))
        return

    mpqn = max(1, min(0xFFFFFF, int(round(60_000_000.0 / safe_bpm))))
    tps = (safe_bpm / 60.0) * float(ticks_per_quarter)
    raw_events: List[Tuple[int, int, bytes]] = [
        (0, 0, bytes([0xFF, 0x51, 0x03]) + mpqn.to_bytes(3, "big"))
    ]
    for onset, offset, pitch, conf in notes:
        if offset <= onset:
            continue
        vel = max(1, min(127, int(round(max(0.2, min(1.0, conf)) * 110.0))))
        t0 = max(0, int(round(onset * tps)))
        t1 = max(t0 + 1, int(round(offset * tps)))
        raw_events.append((t0, 2, bytes([0x90, pitch & 0x7F, vel])))
        raw_events.append((t1, 1, bytes([0x80, pitch & 0x7F, 0])))
    raw_events.sort(key=lambda e: (e[0], e[1]))

    track_bytes = bytearray()
    prev = 0
    for tick, _, payload in raw_events:
        track_bytes.extend(_encode_vlq(tick - prev))
        track_bytes.extend(payload)
        prev = tick
    track_bytes.extend(b"\x00\xFF\x2F\x00")
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_quarter)
    body = b"MTrk" + struct.pack(">I", len(track_bytes)) + bytes(track_bytes)
    out_mid.write_bytes(header + body)


def _index_wavs(raw_dir: pathlib.Path) -> Dict[str, pathlib.Path]:
    return {p.name: p for p in raw_dir.rglob("*.wav")}


def _find_matching_wav(
    wav_index: Dict[str, pathlib.Path], stem: str, variant: str
) -> Optional[pathlib.Path]:
    for suffix in AUDIO_SUFFIX_MAP[variant]:
        cand = wav_index.get(f"{stem}{suffix}")
        if cand is not None:
            return cand
    return None


def _mixdown_to_mono_pcm16(src_wav: pathlib.Path, dst_wav: pathlib.Path) -> None:
    if _sf is not None:
        audio, sr = _sf.read(str(src_wav), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        _sf.write(str(dst_wav), mono, sr, subtype="PCM_16")
        return

    with wave.open(str(src_wav), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if ch == 1 and sw == 2:
        shutil.copy2(src_wav, dst_wav)
        return
    if sw != 2:
        raise ValueError(
            f"Mixdown without soundfile requires PCM16 WAV (got {sw} bytes/sample): {src_wav}"
        )
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    mono_samples = [
        max(-32768, min(32767, sum(samples[i : i + ch]) // ch))
        for i in range(0, len(samples), ch)
    ]
    with wave.open(str(dst_wav), "wb") as out_wf:
        out_wf.setnchannels(1)
        out_wf.setsampwidth(2)
        out_wf.setframerate(sr)
        out_wf.writeframes(struct.pack(f"<{len(mono_samples)}h", *mono_samples))


def convert_guitarset(
    raw_dir: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    audio_variant: str = "mic",
    min_confidence: float = 0.0,
    mixdown_hex: bool = False,
    symlink: bool = False,
    limit: Optional[int] = None,
    write_manifest: Optional[pathlib.Path] = None,
) -> int:
    jams_files = sorted(raw_dir.rglob("*.jams"))
    if not jams_files:
        raise SystemExit(f"No .jams files found under {raw_dir}")
    wav_index = _index_wavs(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    manifest_clips: List[Dict[str, Any]] = []
    for jams_path in jams_files:
        if limit is not None and converted >= limit:
            break
        stem = jams_path.stem
        src_wav = _find_matching_wav(wav_index, stem, audio_variant)
        if src_wav is None:
            continue

        notes, bpm = parse_jams_notes_and_bpm(jams_path, min_confidence=min_confidence)
        if not notes:
            continue

        dst_wav = out_dir / f"{stem}.wav"
        dst_mid = out_dir / f"{stem}.mid"
        write_midi_file(dst_mid, notes, bpm=bpm)

        if mixdown_hex and src_wav.name.endswith(("_hex.wav", "_hex_cln.wav")):
            _mixdown_to_mono_pcm16(src_wav, dst_wav)
        elif symlink:
            if dst_wav.exists() or dst_wav.is_symlink():
                dst_wav.unlink()
            dst_wav.symlink_to(src_wav.resolve())
        else:
            shutil.copy2(src_wav, dst_wav)

        manifest_clips.append(
            {
                "id": stem,
                "audio": str(dst_wav.resolve()),
                "ref_midi": str(dst_mid.resolve()),
                "ref_bpm": bpm,
            }
        )
        converted += 1

    if write_manifest is not None:
        write_manifest.parent.mkdir(parents=True, exist_ok=True)
        write_manifest.write_text(json.dumps({"clips": manifest_clips}, indent=2), encoding="utf-8")
        print(f"Wrote benchmark manifest with {converted} clips to {write_manifest}")

    print(f"Converted {converted} GuitarSet tracks into {out_dir}")
    return converted


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            f"Prepare GuitarSet ({ZENODO_URL}, {LICENSE}) as <track>.wav + <track>.mid pairs "
            "for train_transcriber_onnx.py and eval_overtone.py."
        )
    )
    p.add_argument("--raw-dir", type=pathlib.Path, required=True, help="Directory holding archives/extracted data.")
    p.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output directory for <track>.wav/.mid pairs.")
    p.add_argument("--download", action="store_true", help="Opt-in download from Zenodo record 3371780.")
    p.add_argument(
        "--files",
        nargs="+",
        default=["annotation.zip", "audio_mono-mic.zip"],
        help="Archives to download when --download is set (default: annotation.zip audio_mono-mic.zip).",
    )
    p.add_argument("--extract", action="store_true", help="Extract .zip archives inside --raw-dir.")
    p.add_argument(
        "--audio-variant",
        choices=("mic", "mix", "hex", "hex_cln", "auto"),
        default="mic",
        help="GuitarSet audio variant to pair with each JAMS file.",
    )
    p.add_argument("--mixdown-hex", action="store_true", help="Mix 6-channel hex WAVs down to mono PCM16.")
    p.add_argument("--min-confidence", type=float, default=0.0, help="Drop JAMS observations below confidence.")
    p.add_argument("--symlink", action="store_true", help="Symlink WAVs instead of copying.")
    p.add_argument("--limit", type=int, help="Convert at most N tracks (useful for quick benchmark excerpts).")
    p.add_argument("--write-manifest", type=pathlib.Path, help="Optional eval_overtone.py manifest JSON path.")
    p.add_argument("--skip-convert", action="store_true", help="Stop after download/extract.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    archives: List[pathlib.Path] = []
    if args.download:
        archives = download_archives(args.raw_dir, args.files)
    else:
        archives = [args.raw_dir / name for name in args.files]
    if args.extract:
        extract_archives(args.raw_dir, archives)
    if args.skip_convert:
        return 0
    convert_guitarset(
        args.raw_dir,
        args.out_dir,
        audio_variant=args.audio_variant,
        min_confidence=args.min_confidence,
        mixdown_hex=args.mixdown_hex,
        symlink=args.symlink,
        limit=args.limit,
        write_manifest=args.write_manifest,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Dataset preparation helpers for multi-instrument transcriber training & eval.

Provides stdlib + optional-``mido`` utilities (with pure-Python Standard MIDI
File fallbacks when ``mido`` is not installed) for:
  - Stripping GM percussion (channel 9) note events from Slakh2100 MIDI files
    while preserving tempo, time signature, CC64 sustain, and pitchwheel events
    on melodic channels (0..8, 10..15).
  - Converting MusicNet CSV annotations (sample-indexed) into Format 0 SMF MIDI
    with per-instrument melodic channels.
  - Generating ``eval_overtone.py`` benchmark manifest JSON files from folders
    containing ``<track>.wav`` + ``<track>.mid`` pairs.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import struct
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import mido as _mido
except ImportError:
    _mido = None

DRUM_CHANNEL = 9
MELODIC_CHANNELS: Tuple[int, ...] = tuple(ch for ch in range(16) if ch != DRUM_CHANNEL)


def _encode_vlq(value: int) -> bytes:
    """Encode a non-negative integer as a MIDI variable-length quantity."""
    n = max(0, int(value))
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def _decode_vlq(data: bytes, offset: int) -> Tuple[int, int]:
    """Decode a MIDI VLQ starting at ``offset``; returns ``(value, new_offset)``."""
    value = 0
    while True:
        if offset >= len(data):
            raise ValueError("Truncated MIDI VLQ")
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            return value, offset


def _strip_midi_drums_mido(src_mid: pathlib.Path, dst_mid: pathlib.Path) -> int:
    assert _mido is not None
    src = _mido.MidiFile(str(src_mid))
    dst = _mido.MidiFile(type=src.type, ticks_per_beat=src.ticks_per_beat)
    removed = 0
    for src_track in src.tracks:
        dst_track = _mido.MidiTrack()
        pending_ticks = 0
        for msg in src_track:
            if msg.type in ("note_on", "note_off") and getattr(msg, "channel", None) == DRUM_CHANNEL:
                pending_ticks += int(msg.time)
                removed += 1
                continue
            dst_track.append(msg.copy(time=int(msg.time) + pending_ticks))
            pending_ticks = 0
        if pending_ticks > 0:
            if dst_track and dst_track[-1].type == "end_of_track":
                dst_track[-1] = dst_track[-1].copy(time=int(dst_track[-1].time) + pending_ticks)
            else:
                dst_track.append(_mido.MetaMessage("end_of_track", time=pending_ticks))
        dst.tracks.append(dst_track)
    dst.save(str(dst_mid))
    return removed


def _strip_midi_drums_smf(src_mid: pathlib.Path, dst_mid: pathlib.Path) -> int:
    """Pure-Python SMF parser/writer fallback that strips channel 9 note events."""
    raw = src_mid.read_bytes()
    if len(raw) < 14 or raw[:4] != b"MThd":
        raise ValueError(f"Not a valid Standard MIDI File: {src_mid}")
    hdr_len, smf_fmt, n_tracks, division = struct.unpack(">IHHH", raw[4:14])
    pos = 8 + hdr_len

    out_chunks: List[bytes] = []
    removed = 0
    for _ in range(n_tracks):
        if pos + 8 > len(raw) or raw[pos : pos + 4] != b"MTrk":
            raise ValueError(f"Malformed MTrk chunk in {src_mid}")
        chunk_len = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        chunk_end = pos + 8 + chunk_len
        if chunk_end > len(raw):
            raise ValueError(f"Truncated MTrk chunk in {src_mid}")

        cur = pos + 8
        running_status = 0
        pending_delta = 0
        out_track = bytearray()
        saw_eot = False

        while cur < chunk_end:
            delta, cur = _decode_vlq(raw, cur)
            if cur >= chunk_end:
                raise ValueError(f"Truncated MIDI event in {src_mid}")
            first = raw[cur]
            if first == 0xFF:
                # Meta event
                cur += 1
                if cur >= chunk_end:
                    raise ValueError(f"Truncated meta event in {src_mid}")
                meta_type = raw[cur]
                cur += 1
                meta_len, cur = _decode_vlq(raw, cur)
                meta_data = raw[cur : cur + meta_len]
                cur += meta_len
                if len(meta_data) != meta_len:
                    raise ValueError(f"Truncated meta payload in {src_mid}")
                out_track.extend(_encode_vlq(delta + pending_delta))
                out_track.append(0xFF)
                out_track.append(meta_type)
                out_track.extend(_encode_vlq(meta_len))
                out_track.extend(meta_data)
                pending_delta = 0
                if meta_type == 0x2F:
                    saw_eot = True
                continue
            if first in (0xF0, 0xF7):
                # SysEx event
                cur += 1
                sx_len, cur = _decode_vlq(raw, cur)
                sx_data = raw[cur : cur + sx_len]
                cur += sx_len
                if len(sx_data) != sx_len:
                    raise ValueError(f"Truncated SysEx payload in {src_mid}")
                out_track.extend(_encode_vlq(delta + pending_delta))
                out_track.append(first)
                out_track.extend(_encode_vlq(sx_len))
                out_track.extend(sx_data)
                pending_delta = 0
                continue

            if first & 0x80:
                status = first
                running_status = status
                cur += 1
            else:
                if running_status == 0:
                    raise ValueError(f"Missing running status in {src_mid}")
                status = running_status

            hi = status & 0xF0
            ch = status & 0x0F
            n_data = 1 if hi in (0xC0, 0xD0) else 2
            msg_data = raw[cur : cur + n_data]
            cur += n_data
            if len(msg_data) != n_data:
                raise ValueError(f"Truncated channel event in {src_mid}")

            if hi in (0x80, 0x90) and ch == DRUM_CHANNEL:
                pending_delta += delta
                removed += 1
                continue

            out_track.extend(_encode_vlq(delta + pending_delta))
            out_track.append(status)
            out_track.extend(msg_data)
            pending_delta = 0

        if not saw_eot:
            out_track.extend(_encode_vlq(pending_delta))
            out_track.extend(b"\xFF\x2F\x00")
        out_chunks.append(b"MTrk" + struct.pack(">I", len(out_track)) + bytes(out_track))
        pos = chunk_end

    header = b"MThd" + struct.pack(">IHHH", 6, smf_fmt, len(out_chunks), division)
    dst_mid.write_bytes(header + b"".join(out_chunks))
    return removed


def strip_midi_drums(src_mid: pathlib.Path, dst_mid: pathlib.Path) -> int:
    """Remove GM drum channel (ch 9) note events while preserving melodic events.

    Preserves tempo, time signature, CC64 sustain, and pitchwheel messages on
    all melodic channels (0..8, 10..15). Returns the number of dropped note
    events. Uses ``mido`` when installed and falls back to a pure-Python SMF
    parser/writer otherwise.
    """
    src_path = pathlib.Path(src_mid)
    dst_path = pathlib.Path(dst_mid)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if _mido is not None:
        return _strip_midi_drums_mido(src_path, dst_path)
    return _strip_midi_drums_smf(src_path, dst_path)


def _write_musicnet_midi_mido(
    dst_mid: pathlib.Path,
    notes: Sequence[Tuple[float, float, int, int]],
    inst_to_channel: Dict[int, int],
    *,
    ticks_per_quarter: int,
    bpm: float,
) -> None:
    assert _mido is not None
    safe_bpm = max(1.0, float(bpm))
    mpqn = max(1, min(0xFFFFFF, int(round(60_000_000.0 / safe_bpm))))
    tps = (safe_bpm / 60.0) * float(ticks_per_quarter)

    mid = _mido.MidiFile(type=0, ticks_per_beat=ticks_per_quarter)
    track = _mido.MidiTrack()
    mid.tracks.append(track)

    events: List[Tuple[int, int, _mido.Message]] = [
        (0, 0, _mido.MetaMessage("set_tempo", tempo=mpqn, time=0))
    ]
    for inst, ch in sorted(inst_to_channel.items()):
        prog = max(0, min(127, int(inst) - 1))
        events.append((0, 1, _mido.Message("program_change", channel=ch, program=prog, time=0)))

    for start_sec, end_sec, inst, pitch in notes:
        ch = inst_to_channel[inst]
        t0 = max(0, int(round(start_sec * tps)))
        t1 = max(t0 + 1, int(round(end_sec * tps)))
        events.append((t1, 2, _mido.Message("note_off", channel=ch, note=pitch, velocity=0, time=0)))
        events.append((t0, 3, _mido.Message("note_on", channel=ch, note=pitch, velocity=96, time=0)))

    events.sort(key=lambda e: (e[0], e[1]))
    prev_tick = 0
    for tick, _, msg in events:
        track.append(msg.copy(time=tick - prev_tick))
        prev_tick = tick
    mid.save(str(dst_mid))


def _write_musicnet_midi_smf(
    dst_mid: pathlib.Path,
    notes: Sequence[Tuple[float, float, int, int]],
    inst_to_channel: Dict[int, int],
    *,
    ticks_per_quarter: int,
    bpm: float,
) -> None:
    safe_bpm = max(1.0, float(bpm))
    mpqn = max(1, min(0xFFFFFF, int(round(60_000_000.0 / safe_bpm))))
    tps = (safe_bpm / 60.0) * float(ticks_per_quarter)

    events: List[Tuple[int, int, bytes]] = [
        (0, 0, bytes([0xFF, 0x51, 0x03]) + mpqn.to_bytes(3, "big"))
    ]
    for inst, ch in sorted(inst_to_channel.items()):
        prog = max(0, min(127, int(inst) - 1))
        events.append((0, 1, bytes([0xC0 | (ch & 0x0F), prog & 0x7F])))

    for start_sec, end_sec, inst, pitch in notes:
        ch = inst_to_channel[inst] & 0x0F
        t0 = max(0, int(round(start_sec * tps)))
        t1 = max(t0 + 1, int(round(end_sec * tps)))
        events.append((t1, 2, bytes([0x80 | ch, pitch & 0x7F, 0])))
        events.append((t0, 3, bytes([0x90 | ch, pitch & 0x7F, 96])))

    events.sort(key=lambda e: (e[0], e[1]))
    track_bytes = bytearray()
    prev_tick = 0
    for tick, _, payload in events:
        track_bytes.extend(_encode_vlq(tick - prev_tick))
        track_bytes.extend(payload)
        prev_tick = tick
    track_bytes.extend(b"\x00\xFF\x2F\x00")
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_quarter)
    body = b"MTrk" + struct.pack(">I", len(track_bytes)) + bytes(track_bytes)
    dst_mid.write_bytes(header + body)


def musicnet_csv_to_midi(
    src_csv: pathlib.Path,
    dst_mid: pathlib.Path,
    source_sr: int = 44100,
    *,
    ticks_per_quarter: int = 1000,
    bpm: float = 120.0,
) -> int:
    """Convert a MusicNet CSV annotation into Format 0 SMF MIDI.

    Expects CSV columns ``start_time,end_time,instrument,note,start_beat,
    end_beat,note_value`` where ``start_time`` and ``end_time`` are sample
    offsets at ``source_sr``. Distinct instruments are mapped onto melodic
    channels (skipping GM drum channel 9). Returns the number of notes written.
    """
    if source_sr <= 0:
        raise ValueError(f"source_sr must be positive, got {source_sr}")
    src_path = pathlib.Path(src_csv)
    dst_path = pathlib.Path(dst_mid)
    notes: List[Tuple[float, float, int, int]] = []
    instruments = set()

    with src_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"start_time", "end_time", "instrument", "note"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"MusicNet CSV {src_path} missing required columns {sorted(required)}; "
                f"got {reader.fieldnames}"
            )
        for row in reader:
            if not row or row.get("start_time") is None:
                continue
            start_samp = float(row["start_time"])
            end_samp = float(row["end_time"])
            if end_samp <= start_samp:
                continue
            pitch = int(round(float(row["note"])))
            if pitch < 0 or pitch > 127:
                continue
            inst = int(round(float(row["instrument"])))
            start_sec = start_samp / float(source_sr)
            end_sec = end_samp / float(source_sr)
            notes.append((start_sec, end_sec, inst, pitch))
            instruments.add(inst)

    inst_to_channel: Dict[int, int] = {
        inst: MELODIC_CHANNELS[idx % len(MELODIC_CHANNELS)]
        for idx, inst in enumerate(sorted(instruments))
    }

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if _mido is not None:
        _write_musicnet_midi_mido(
            dst_path,
            notes,
            inst_to_channel,
            ticks_per_quarter=ticks_per_quarter,
            bpm=bpm,
        )
    else:
        _write_musicnet_midi_smf(
            dst_path,
            notes,
            inst_to_channel,
            ticks_per_quarter=ticks_per_quarter,
            bpm=bpm,
        )
    return len(notes)


def write_manifest(
    data_root: pathlib.Path,
    out_json: pathlib.Path,
    limit: Optional[int] = None,
) -> int:
    """Write an ``eval_overtone.py`` manifest JSON from ``<track>.wav``+``.mid`` pairs."""
    root = pathlib.Path(data_root)
    if not root.is_dir():
        raise ValueError(f"Data root does not exist or is not a directory: {root}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")

    pairs = [
        (wav, wav.with_suffix(".mid"))
        for wav in sorted(root.rglob("*.wav"))
        if wav.with_suffix(".mid").is_file()
    ]
    if limit is not None:
        pairs = pairs[:limit]

    stems = [wav.stem for wav, _ in pairs]
    has_dup_stems = len(stems) != len(set(stems))
    clips: List[Dict[str, str]] = []
    for wav, mid in pairs:
        if has_dup_stems:
            clip_id = wav.relative_to(root).with_suffix("").as_posix()
        else:
            clip_id = wav.stem
        clips.append(
            {
                "id": clip_id,
                "audio": str(wav.resolve()),
                "ref_midi": str(mid.resolve()),
            }
        )

    out_path = pathlib.Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"clips": clips}, indent=2), encoding="utf-8")
    return len(clips)


def _cmd_clean_slakh(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.dir)
    if not root.is_dir():
        raise SystemExit(f"Directory not found: {root}")
    raw_mids = sorted(root.rglob("*_raw.mid"))
    total_removed = 0
    for src_mid in raw_mids:
        clean_name = src_mid.name[: -len("_raw.mid")] + ".mid"
        dst_mid = src_mid.with_name(clean_name)
        total_removed += strip_midi_drums(src_mid, dst_mid)
    print(f"Cleaned {len(raw_mids)} Slakh MIDI file(s) in {root} (removed {total_removed} drum note events)")
    return 0


def _cmd_convert_musicnet(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.dir)
    if not root.is_dir():
        raise SystemExit(f"Directory not found: {root}")
    csv_files = sorted(root.rglob("*.csv"))
    total_notes = 0
    for src_csv in csv_files:
        dst_mid = src_csv.with_suffix(".mid")
        total_notes += musicnet_csv_to_midi(src_csv, dst_mid, source_sr=args.sr)
    print(f"Converted {len(csv_files)} MusicNet CSV file(s) in {root} ({total_notes} notes written)")
    return 0


def _cmd_manifest(args: argparse.Namespace) -> int:
    count = write_manifest(args.dir, args.out, limit=args.limit)
    print(f"Wrote benchmark manifest with {count} clip(s) to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare multi-instrument datasets (Slakh2100, MusicNet) and benchmark manifests."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_slakh = sub.add_parser(
        "clean-slakh",
        help="Strip GM drum channel (ch 9) notes from *_raw.mid into <track>.mid.",
    )
    p_slakh.add_argument("--dir", type=pathlib.Path, required=True, help="Directory to scan recursively.")
    p_slakh.set_defaults(func=_cmd_clean_slakh)

    p_mn = sub.add_parser(
        "convert-musicnet",
        help="Convert MusicNet *.csv annotations into melodic-channel <track>.mid files.",
    )
    p_mn.add_argument("--dir", type=pathlib.Path, required=True, help="Directory to scan recursively.")
    p_mn.add_argument("--sr", type=int, default=44100, help="Source audio sample rate (default: 44100).")
    p_mn.set_defaults(func=_cmd_convert_musicnet)

    p_man = sub.add_parser(
        "manifest",
        help="Write an eval_overtone.py benchmark manifest JSON from <track>.wav + <track>.mid pairs.",
    )
    p_man.add_argument("--dir", type=pathlib.Path, required=True, help="Dataset directory.")
    p_man.add_argument("--out", type=pathlib.Path, required=True, help="Output manifest JSON path.")
    p_man.add_argument("--limit", type=int, default=None, help="Optional max number of clips.")
    p_man.set_defaults(func=_cmd_manifest)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

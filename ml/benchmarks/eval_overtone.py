"""Benchmark harness for Overtone separation, transcription, rhythm, and key metrics.

Evaluates either Overtone CLI outputs (`overtone.exe`) or precomputed WAV/MIDI/MusicXML
predictions against ground-truth references using only stdlib + numpy (with optional
`soundfile` and `mido` acceleration when installed).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import wave
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

try:
    import soundfile as _sf
except ImportError:
    _sf = None

try:
    import mido as _mido
except ImportError:
    _mido = None

STEM_NAMES: Tuple[str, ...] = ("vocals", "bass", "drums", "other")
OPTIONAL_STEM_NAMES: Tuple[str, ...] = ("guitar", "piano")
ALL_STEM_NAMES: Tuple[str, ...] = STEM_NAMES + OPTIONAL_STEM_NAMES
NOTE_TO_PC: Dict[str, int] = {
    "C": 0,
    "B#": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "FB": 4,
    "F": 5,
    "E#": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
    "CB": 11,
}
PC_NAMES: Tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "Eb",
    "E",
    "F",
    "F#",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)
# Circle-of-fifths major tonic pitch class for fifths in -7..+7.
FIFTHS_TO_MAJOR_PC: Dict[int, int] = {f: (f * 7) % 12 for f in range(-7, 8)}


@dataclass(frozen=True)
class NoteEvent:
    onset: float
    offset: float
    pitch: int


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or audio.shape[1] == 0:
        return audio
    new_len = max(1, int(round(audio.shape[1] * (float(dst_sr) / float(src_sr)))))
    x_old = np.arange(audio.shape[1], dtype=np.float64)
    x_new = np.linspace(0.0, float(audio.shape[1] - 1), new_len, dtype=np.float64)
    return np.vstack([np.interp(x_new, x_old, ch) for ch in audio]).astype(np.float64)


def read_wav(path: pathlib.Path) -> Tuple[np.ndarray, int]:
    """Read WAV as float64 array shaped [channels, samples]."""
    if _sf is not None:
        data, sr = _sf.read(str(path), dtype="float64", always_2d=True)
        return data.T.astype(np.float64, copy=False), int(sr)

    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        frames = wf.getnframes()
        raw = wf.readframes(frames)

    if frames == 0 or channels == 0:
        return np.zeros((max(1, channels), 0), dtype=np.float64), int(sr)

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        val = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        val = np.where(val & 0x800000, val - 0x1000000, val)
        arr = val.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sampwidth} bytes in {path}")

    return arr.reshape(-1, channels).T, int(sr)


def write_wav_pcm16(path: pathlib.Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write [channels, samples] or [samples] float array as PCM16 WAV."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    channels, _ = arr.shape
    pcm = np.clip(np.round(arr.T * 32767.0), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def wav_duration_sec(path: pathlib.Path) -> float:
    if _sf is not None:
        info = _sf.info(str(path))
        return float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            return float(wf.getnframes()) / float(sr) if sr > 0 else 0.0
    except wave.Error:
        return 0.0


def _align_audio_pair(
    ref: np.ndarray, ref_sr: int, est: np.ndarray, est_sr: int
) -> Tuple[np.ndarray, np.ndarray]:
    if est_sr != ref_sr:
        est = _resample_linear(est, est_sr, ref_sr)
    if ref.shape[0] != est.shape[0]:
        if ref.shape[0] == 1 and est.shape[0] >= 2:
            est = np.mean(est[:2], axis=0, keepdims=True)
        elif est.shape[0] == 1 and ref.shape[0] >= 2:
            est = np.repeat(est, ref.shape[0], axis=0)
        else:
            c = min(ref.shape[0], est.shape[0])
            ref = ref[:c]
            est = est[:c]
    n = min(ref.shape[1], est.shape[1])
    return ref[:, :n], est[:, :n]


def compute_sdr_db(ref: np.ndarray, est: np.ndarray, eps: float = 1e-12) -> Optional[float]:
    """Compute classic SDR (dB); returns None when reference is silent."""
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    e = np.asarray(est, dtype=np.float64).reshape(-1)
    n = min(r.size, e.size)
    if n == 0:
        return None
    r, e = r[:n], e[:n]
    ref_pow = float(np.dot(r, r))
    if ref_pow <= eps:
        return None
    noise = r - e
    noise_pow = float(np.dot(noise, noise))
    return float(10.0 * np.log10((ref_pow + eps) / (noise_pow + eps)))


def compute_si_sdr_db(ref: np.ndarray, est: np.ndarray, eps: float = 1e-12) -> Optional[float]:
    """Compute zero-mean scale-invariant SDR (SI-SDR, dB); returns None if ref is silent."""
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    e = np.asarray(est, dtype=np.float64).reshape(-1)
    n = min(r.size, e.size)
    if n == 0:
        return None
    r = r[:n] - float(np.mean(r[:n]))
    e = e[:n] - float(np.mean(e[:n]))
    ref_pow = float(np.dot(r, r))
    if ref_pow <= eps:
        return None
    alpha = float(np.dot(e, r)) / (ref_pow + eps)
    s_target = alpha * r
    e_noise = e - s_target
    target_pow = float(np.dot(s_target, s_target))
    noise_pow = float(np.dot(e_noise, e_noise))
    return float(10.0 * np.log10((target_pow + eps) / (noise_pow + eps)))


def _encode_vlq(value: int) -> bytes:
    v = max(0, int(value))
    out = [v & 0x7F]
    v >>= 7
    while v:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    return bytes(reversed(out))


def write_smf_type0(
    path: pathlib.Path,
    notes: Sequence[NoteEvent],
    bpm: float = 120.0,
    ticks_per_quarter: int = 480,
) -> None:
    """Write a minimal Standard MIDI File (Format 0) using stdlib only."""
    safe_bpm = bpm if (math.isfinite(bpm) and bpm > 0.0) else 120.0
    mpqn = max(1, min(0xFFFFFF, int(round(60_000_000.0 / safe_bpm))))
    tps = (safe_bpm / 60.0) * float(ticks_per_quarter)

    raw_events: List[Tuple[int, int, bytes]] = [
        (0, 0, bytes([0xFF, 0x51, 0x03]) + mpqn.to_bytes(3, "big"))
    ]
    for n in notes:
        if not (math.isfinite(n.onset) and math.isfinite(n.offset)) or n.offset <= n.onset:
            continue
        pitch = max(0, min(127, int(n.pitch)))
        t0 = max(0, int(round(n.onset * tps)))
        t1 = max(t0 + 1, int(round(n.offset * tps)))
        raw_events.append((t0, 2, bytes([0x90, pitch, 96])))
        raw_events.append((t1, 1, bytes([0x80, pitch, 0])))

    raw_events.sort(key=lambda item: (item[0], item[1]))
    track = bytearray()
    prev_tick = 0
    for tick, _, payload in raw_events:
        track.extend(_encode_vlq(tick - prev_tick))
        track.extend(payload)
        prev_tick = tick
    track.extend(b"\x00\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_quarter)
    body = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + body)


def _read_vlq(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    while True:
        if pos >= len(buf):
            raise ValueError("Truncated MIDI variable-length quantity")
        b = buf[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos


def _parse_smf_pure(path: pathlib.Path) -> Tuple[List[NoteEvent], Optional[float]]:
    data = path.read_bytes()
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError(f"Invalid MIDI header in {path}")
    hdr_len, _fmt, n_tracks, division = struct.unpack(">IHHH", data[4:14])
    if division & 0x8000:
        raise ValueError(f"SMPTE MIDI time division not supported in {path}")
    tpq = max(1, division)
    pos = 8 + hdr_len

    # (tick, order, kind, payload)
    events: List[Tuple[int, int, str, Any]] = []
    for _ in range(n_tracks):
        if pos + 8 > len(data):
            break
        chunk_id = data[pos : pos + 4]
        chunk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        pos += 8
        chunk = data[pos : pos + chunk_len]
        pos += chunk_len
        if chunk_id != b"MTrk":
            continue

        cur = 0
        tick = 0
        running_status = 0
        while cur < len(chunk):
            delta, cur = _read_vlq(chunk, cur)
            tick += delta
            if cur >= len(chunk):
                break
            status = chunk[cur]
            if status & 0x80:
                cur += 1
                if status < 0xF0:
                    running_status = status
            else:
                if running_status == 0:
                    raise ValueError(f"MIDI running status missing in {path}")
                status = running_status

            if status == 0xFF:
                if cur >= len(chunk):
                    break
                meta_type = chunk[cur]
                cur += 1
                meta_len, cur = _read_vlq(chunk, cur)
                meta_data = chunk[cur : cur + meta_len]
                cur += meta_len
                if meta_type == 0x51 and len(meta_data) == 3:
                    mpqn = int.from_bytes(meta_data, "big")
                    if mpqn > 0:
                        events.append((tick, 0, "tempo", mpqn))
                elif meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):
                sys_len, cur = _read_vlq(chunk, cur)
                cur += sys_len
            else:
                msg_type = status & 0xF0
                ch = status & 0x0F
                if msg_type in (0xC0, 0xD0):
                    cur += 1
                else:
                    if cur + 1 >= len(chunk):
                        break
                    d1, d2 = chunk[cur], chunk[cur + 1]
                    cur += 2
                    if msg_type == 0x90 and d2 > 0:
                        events.append((tick, 2, "on", (ch, d1)))
                    elif msg_type == 0x80 or (msg_type == 0x90 and d2 == 0):
                        events.append((tick, 1, "off", (ch, d1)))

    events.sort(key=lambda e: (e[0], e[1]))
    mpqn = 500_000  # MIDI default: 120 BPM.
    first_bpm: Optional[float] = None
    last_tick = 0
    t_sec = 0.0
    active: Dict[Tuple[int, int], List[float]] = {}
    notes: List[NoteEvent] = []

    for tick, _, kind, payload in events:
        if tick > last_tick:
            t_sec += ((tick - last_tick) / float(tpq)) * (float(mpqn) / 1_000_000.0)
            last_tick = tick
        if kind == "tempo":
            mpqn = int(payload)
            if first_bpm is None:
                first_bpm = 60_000_000.0 / float(mpqn)
        elif kind == "on":
            active.setdefault(payload, []).append(t_sec)
        elif kind == "off":
            stack = active.get(payload)
            if stack:
                onset = stack.pop(0)
                if t_sec > onset:
                    notes.append(NoteEvent(onset=onset, offset=t_sec, pitch=int(payload[1])))

    notes.sort(key=lambda n: (n.onset, n.pitch, n.offset))
    return notes, first_bpm


def parse_midi(path: pathlib.Path) -> Tuple[List[NoteEvent], Optional[float]]:
    if _mido is None:
        return _parse_smf_pure(path)

    mid = _mido.MidiFile(str(path))
    first_bpm: Optional[float] = None
    active: Dict[Tuple[int, int], List[float]] = {}
    notes: List[NoteEvent] = []
    t_sec = 0.0
    for msg in mid:
        t_sec += float(msg.time)
        if msg.type == "set_tempo" and first_bpm is None and msg.tempo > 0:
            first_bpm = float(_mido.tempo2bpm(msg.tempo))
        elif msg.type == "note_on" and msg.velocity > 0:
            key = (getattr(msg, "channel", 0), int(msg.note))
            active.setdefault(key, []).append(t_sec)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (getattr(msg, "channel", 0), int(msg.note))
            stack = active.get(key)
            if stack:
                onset = stack.pop(0)
                if t_sec > onset:
                    notes.append(NoteEvent(onset=onset, offset=t_sec, pitch=int(msg.note)))
    notes.sort(key=lambda n: (n.onset, n.pitch, n.offset))
    return notes, first_bpm


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _key_from_fifths(fifths: int, mode: str) -> Optional[str]:
    maj_pc = FIFTHS_TO_MAJOR_PC.get(fifths)
    if maj_pc is None:
        return None
    m = mode.strip().lower()
    if m == "minor":
        return f"{PC_NAMES[(maj_pc + 9) % 12]} minor"
    return f"{PC_NAMES[maj_pc]} major"


def parse_musicxml(path: pathlib.Path) -> Tuple[List[NoteEvent], Optional[float], Optional[str]]:
    """Parse note events, tempo (BPM), and key signature from MusicXML (.musicxml/.xml/.mxl)."""
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path, "r") as zf:
            xml_names = [
                name for name in zf.namelist()
                if name.lower().endswith(".xml") and not name.upper().startswith("META-INF/")
            ]
            if not xml_names:
                raise ValueError(f"No XML score found inside {path}")
            root = ET.fromstring(zf.read(xml_names[0]))
    else:
        root = ET.parse(path).getroot()

    bpm: Optional[float] = None
    key_str: Optional[str] = None
    notes: List[NoteEvent] = []
    # Parse first part to match single-instrument Overtone score output.
    parts = [el for el in root if _local_tag(el.tag) == "part"]
    target_parts = parts[:1] if parts else [root]

    for part in target_parts:
        divisions = 1
        cur_bpm = 120.0
        time_sec = 0.0
        last_onset_sec = 0.0
        tied_active: Dict[Tuple[str, int], int] = {}

        for measure in part:
            if _local_tag(measure.tag) != "measure":
                continue
            for child in measure:
                tag = _local_tag(child.tag)
                if tag == "attributes":
                    for attr in child:
                        atag = _local_tag(attr.tag)
                        if atag == "divisions" and attr.text:
                            divisions = max(1, int(attr.text.strip()))
                        elif atag == "key" and key_str is None:
                            fifths_el = next((x for x in attr if _local_tag(x.tag) == "fifths"), None)
                            mode_el = next((x for x in attr if _local_tag(x.tag) == "mode"), None)
                            if fifths_el is not None and fifths_el.text:
                                mode = mode_el.text if (mode_el is not None and mode_el.text) else "major"
                                key_str = _key_from_fifths(int(fifths_el.text.strip()), mode)
                elif tag == "direction":
                    for sub in child.iter():
                        stag = _local_tag(sub.tag)
                        if stag == "sound" and "tempo" in sub.attrib:
                            try:
                                val = float(sub.attrib["tempo"])
                                if val > 0:
                                    cur_bpm = val
                                    if bpm is None:
                                        bpm = val
                            except ValueError:
                                pass
                        elif stag == "per-minute" and sub.text and bpm is None:
                            try:
                                val = float(sub.text.strip())
                                if val > 0:
                                    cur_bpm = val
                                    bpm = val
                            except ValueError:
                                pass
                elif tag == "sound" and "tempo" in child.attrib:
                    try:
                        val = float(child.attrib["tempo"])
                        if val > 0:
                            cur_bpm = val
                            if bpm is None:
                                bpm = val
                    except ValueError:
                        pass
                elif tag == "backup":
                    dur_el = next((x for x in child if _local_tag(x.tag) == "duration"), None)
                    if dur_el is not None and dur_el.text:
                        sec = (float(dur_el.text.strip()) / float(divisions)) * (60.0 / cur_bpm)
                        time_sec = max(0.0, time_sec - sec)
                elif tag == "forward":
                    dur_el = next((x for x in child if _local_tag(x.tag) == "duration"), None)
                    if dur_el is not None and dur_el.text:
                        time_sec += (float(dur_el.text.strip()) / float(divisions)) * (60.0 / cur_bpm)
                elif tag == "note":
                    is_chord = any(_local_tag(x.tag) == "chord" for x in child)
                    is_rest = any(_local_tag(x.tag) == "rest" for x in child)
                    dur_el = next((x for x in child if _local_tag(x.tag) == "duration"), None)
                    dur_sec = (
                        (float(dur_el.text.strip()) / float(divisions)) * (60.0 / cur_bpm)
                        if (dur_el is not None and dur_el.text)
                        else 0.0
                    )
                    onset = last_onset_sec if is_chord else time_sec
                    if not is_chord:
                        last_onset_sec = time_sec
                        time_sec += dur_sec

                    if is_rest or dur_sec <= 0.0:
                        continue
                    pitch_el = next((x for x in child if _local_tag(x.tag) == "pitch"), None)
                    if pitch_el is None:
                        continue
                    step_el = next((x for x in pitch_el if _local_tag(x.tag) == "step"), None)
                    oct_el = next((x for x in pitch_el if _local_tag(x.tag) == "octave"), None)
                    alt_el = next((x for x in pitch_el if _local_tag(x.tag) == "alter"), None)
                    if step_el is None or oct_el is None or not step_el.text or not oct_el.text:
                        continue
                    pc = NOTE_TO_PC.get(step_el.text.strip().upper(), 0)
                    alter = int(round(float(alt_el.text.strip()))) if (alt_el is not None and alt_el.text) else 0
                    octave = int(oct_el.text.strip())
                    midi_pitch = (octave + 1) * 12 + pc + alter
                    voice_el = next((x for x in child if _local_tag(x.tag) == "voice"), None)
                    voice = voice_el.text.strip() if (voice_el is not None and voice_el.text) else "1"
                    tie_types = {
                        x.attrib.get("type", "")
                        for x in child
                        if _local_tag(x.tag) == "tie"
                    }
                    tkey = (voice, midi_pitch)
                    if "stop" in tie_types and tkey in tied_active:
                        idx = tied_active[tkey]
                        prev = notes[idx]
                        notes[idx] = NoteEvent(
                            onset=prev.onset,
                            offset=max(prev.offset, onset + dur_sec),
                            pitch=prev.pitch,
                        )
                        if "start" not in tie_types:
                            del tied_active[tkey]
                    else:
                        idx = len(notes)
                        notes.append(NoteEvent(onset=onset, offset=onset + dur_sec, pitch=midi_pitch))
                        if "start" in tie_types:
                            tied_active[tkey] = idx

    notes.sort(key=lambda n: (n.onset, n.pitch, n.offset))
    return notes, bpm, key_str


def load_notes(path: pathlib.Path) -> Tuple[List[NoteEvent], Optional[float], Optional[str]]:
    suf = path.suffix.lower()
    if suf in (".mid", ".midi"):
        notes, bpm = parse_midi(path)
        return notes, bpm, None
    if suf in (".musicxml", ".xml", ".mxl"):
        return parse_musicxml(path)
    if suf == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload.get("notes", payload) if isinstance(payload, dict) else payload
        notes = []
        for item in items:
            onset = float(item.get("start_sec", item.get("onset", 0.0)))
            offset = float(item.get("end_sec", item.get("offset", onset)))
            pitch = int(round(float(item.get("midi_pitch", item.get("pitch", 0)))))
            if offset > onset:
                notes.append(NoteEvent(onset=onset, offset=offset, pitch=pitch))
        notes.sort(key=lambda n: (n.onset, n.pitch, n.offset))
        bpm = payload.get("bpm") if isinstance(payload, dict) else None
        key = payload.get("key") if isinstance(payload, dict) else None
        return notes, float(bpm) if bpm is not None else None, key
    raise ValueError(f"Unsupported note file format: {path}")


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _filter_notes(notes: Sequence[NoteEvent], midi_min: int, midi_max: int) -> List[NoteEvent]:
    return [n for n in notes if midi_min <= n.pitch <= midi_max and n.offset > n.onset]


def _notes_to_pianoroll(
    notes: Sequence[NoteEvent],
    num_frames: int,
    hop_sec: float,
    midi_min: int,
    midi_max: int,
) -> np.ndarray:
    num_pitches = midi_max - midi_min + 1
    roll = np.zeros((num_frames, num_pitches), dtype=bool)
    for n in notes:
        p = n.pitch - midi_min
        if p < 0 or p >= num_pitches:
            continue
        f0 = int(math.floor((n.onset / hop_sec) + 0.5))
        f1 = int(math.floor((n.offset / hop_sec) + 0.5))
        if f1 <= f0:
            f0 = max(0, min(num_frames - 1, int(n.onset / hop_sec)))
            f1 = f0 + 1
        f0 = max(0, f0)
        f1 = min(num_frames, f1)
        if f1 > f0:
            roll[f0:f1, p] = True
    return roll


def compute_frame_metrics(
    ref_notes: Sequence[NoteEvent],
    est_notes: Sequence[NoteEvent],
    hop_ms: float = 20.0,
    midi_min: int = 28,
    midi_max: int = 88,
) -> Dict[str, Any]:
    ref_f = _filter_notes(ref_notes, midi_min, midi_max)
    est_f = _filter_notes(est_notes, midi_min, midi_max)
    if not ref_f and not est_f:
        return _prf(0, 0, 0)
    hop_sec = max(1e-4, hop_ms / 1000.0)
    max_t = max((n.offset for n in ref_f + est_f), default=0.0)
    num_frames = max(1, int(math.ceil(max_t / hop_sec)) + 1)
    r_roll = _notes_to_pianoroll(ref_f, num_frames, hop_sec, midi_min, midi_max)
    e_roll = _notes_to_pianoroll(est_f, num_frames, hop_sec, midi_min, midi_max)
    tp = int(np.count_nonzero(r_roll & e_roll))
    fp = int(np.count_nonzero(~r_roll & e_roll))
    fn = int(np.count_nonzero(r_roll & ~e_roll))
    return _prf(tp, fp, fn)


def compute_onset_metrics(
    ref_notes: Sequence[NoteEvent],
    est_notes: Sequence[NoteEvent],
    tol_ms: float = 50.0,
    midi_min: int = 28,
    midi_max: int = 88,
) -> Dict[str, Any]:
    """1-to-1 exact-pitch onset matching using optimal sorted two-pointer matching."""
    tol_sec = max(0.0, tol_ms / 1000.0)
    ref_by_p: Dict[int, List[float]] = {}
    est_by_p: Dict[int, List[float]] = {}
    for n in _filter_notes(ref_notes, midi_min, midi_max):
        ref_by_p.setdefault(n.pitch, []).append(n.onset)
    for n in _filter_notes(est_notes, midi_min, midi_max):
        est_by_p.setdefault(n.pitch, []).append(n.onset)

    tp = 0
    fp = 0
    fn = 0
    for pitch in set(ref_by_p.keys()) | set(est_by_p.keys()):
        rs = sorted(ref_by_p.get(pitch, []))
        es = sorted(est_by_p.get(pitch, []))
        i = 0
        j = 0
        matched = 0
        while i < len(rs) and j < len(es):
            diff = es[j] - rs[i]
            if abs(diff) <= tol_sec + 1e-12:
                matched += 1
                i += 1
                j += 1
            elif diff < -tol_sec:
                j += 1
            else:
                i += 1
        tp += matched
        fn += len(rs) - matched
        fp += len(es) - matched
    return _prf(tp, fp, fn)


def compute_bpm_metrics(ref_bpm: Optional[float], est_bpm: Optional[float], tol_frac: float = 0.04) -> Dict[str, Any]:
    if ref_bpm is None or est_bpm is None or ref_bpm <= 0.0 or est_bpm <= 0.0:
        return {}
    abs_err = abs(est_bpm - ref_bpm)
    exact_hit = abs(est_bpm / ref_bpm - 1.0) <= tol_frac
    octave_err = min(abs(est_bpm / (ref_bpm * factor) - 1.0) for factor in (0.5, 1.0, 2.0))
    return {
        "ref_bpm": float(ref_bpm),
        "est_bpm": float(est_bpm),
        "abs_error": float(abs_err),
        "exact_hit": bool(exact_hit),
        "octave_hit": bool(octave_err <= tol_frac),
    }


def normalize_key(key_str: Optional[str]) -> Optional[Tuple[int, bool]]:
    """Normalize key names such as 'C major', 'Am', 'F# minor', 'Bb maj' to (pc, is_minor)."""
    if not key_str:
        return None
    s = key_str.strip()
    m = re.match(r"^([A-Ga-g][#b]?)\s*(major|maj|minor|min|m)?$", s, flags=re.IGNORECASE)
    if not m:
        return None
    tonic_raw = m.group(1)
    tonic = tonic_raw[0].upper() + (tonic_raw[1:].lower() if len(tonic_raw) > 1 else "")
    pc = NOTE_TO_PC.get(tonic.upper())
    if pc is None:
        return None
    mode_tok = (m.group(2) or "").lower()
    is_minor = mode_tok in ("minor", "min", "m")
    return pc, is_minor


def compute_key_metrics(ref_key: Optional[str], est_key: Optional[str]) -> Dict[str, Any]:
    rk = normalize_key(ref_key)
    ek = normalize_key(est_key)
    if rk is None or ek is None:
        return {}
    exact = rk == ek
    if exact:
        relative = True
    elif rk[1] != ek[1]:
        maj_pc = ek[0] if not ek[1] else rk[0]
        min_pc = ek[0] if ek[1] else rk[0]
        relative = ((maj_pc + 9) % 12) == min_pc
    else:
        relative = False
    return {
        "ref_key": f"{PC_NAMES[rk[0]]} {'minor' if rk[1] else 'major'}",
        "est_key": f"{PC_NAMES[ek[0]]} {'minor' if ek[1] else 'major'}",
        "exact_match": bool(exact),
        "relative_match": bool(relative),
    }


def _resolve_path(base_dir: pathlib.Path, value: Optional[str]) -> Optional[pathlib.Path]:
    if not value:
        return None
    p = pathlib.Path(value)
    return p if p.is_absolute() else (base_dir / p)


def _parse_cli_stdout(stdout: str) -> Tuple[Optional[float], Optional[str]]:
    bpm: Optional[float] = None
    key: Optional[str] = None
    m_tempo = re.search(r"Tempo:\s*([0-9]+(?:\.[0-9]+)?)\s*BPM", stdout, flags=re.IGNORECASE)
    if m_tempo:
        bpm = float(m_tempo.group(1))
    else:
        m_bpm = re.search(r"\bbpm\s*=\s*([0-9]+(?:\.[0-9]+)?)", stdout, flags=re.IGNORECASE)
        if m_bpm:
            bpm = float(m_bpm.group(1))
    m_key = re.search(r"Key:\s*([A-Ga-g][#b]?\s*(?:major|minor|maj|min|m)\b)", stdout, flags=re.IGNORECASE)
    if m_key:
        key = m_key.group(1).strip()
    return bpm, key


def _rms_dbfs(sig: np.ndarray, floor: float = 1e-12) -> float:
    flat = np.asarray(sig, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        return float(10.0 * np.log10(floor))
    mean_sq = float(np.mean(flat * flat))
    return float(10.0 * np.log10(max(floor, mean_sq)))


def evaluate_stems(
    ref_stems: Dict[str, pathlib.Path],
    pred_stems: Dict[str, pathlib.Path],
) -> Dict[str, Any]:
    # MUSDB's "other" includes guitar and piano. When comparing a six-output
    # separator with four references, count those outputs in the backing.
    fold_extras = set(STEM_NAMES) == set(ref_stems)
    aligned_ref: Dict[str, np.ndarray] = {}
    aligned_pred: Dict[str, np.ndarray] = {}
    first_shape: Optional[Tuple[int, ...]] = None
    rate = None
    comparable = set(STEM_NAMES).issubset(ref_stems)
    per_stem: Dict[str, Dict[str, Optional[float]]] = {}
    sdrs: List[float] = []
    si_sdrs: List[float] = []
    silent_leaks_dbfs: List[float] = []
    for name in ALL_STEM_NAMES:
        rp = ref_stems.get(name)
        pp = pred_stems.get(name)
        if rp is None or pp is None or not rp.exists() or not pp.exists():
            continue
        r_wav, r_sr = read_wav(rp)
        p_wav, p_sr = read_wav(pp)
        if name == "other" and fold_extras:
            for key in OPTIONAL_STEM_NAMES:
                extra = pred_stems.get(key)
                if extra is not None and extra.exists():
                    part, sr = read_wav(extra)
                    if sr != p_sr or part.shape != p_wav.shape:
                        raise ValueError(f"Unaligned prediction: {extra}")
                    p_wav += part
        r_al, p_al = _align_audio_pair(r_wav, r_sr, p_wav, p_sr)
        # Only compare remixes when all tracks share the original timeline.
        # Keep individual metrics available for partial or resampled sets.
        if rate is None:
            rate = r_sr
        if first_shape is None:
            first_shape = r_wav.shape
        comparable &= (
            rate == r_sr == p_sr
            and r_wav.shape == p_wav.shape
            and first_shape == r_wav.shape
        )
        aligned_ref[name] = r_al
        aligned_pred[name] = p_al
        sdr = compute_sdr_db(r_al, p_al)
        si_sdr = compute_si_sdr_db(r_al, p_al)
        per_stem[name] = {"sdr_db": sdr, "si_sdr_db": si_sdr}
        if sdr is not None:
            sdrs.append(sdr)
        else:
            silent_leaks_dbfs.append(_rms_dbfs(p_al))
        if si_sdr is not None:
            si_sdrs.append(si_sdr)
    if not per_stem:
        return {}
    remix: Dict[str, Optional[float]] = {}
    if comparable and set(per_stem) == set(ref_stems) and len(aligned_ref) >= 2:
        present = [s for s in ALL_STEM_NAMES if s in aligned_ref]
        for stem in present:
            others_ref = [aligned_ref[s] for s in present if s != stem]
            others_pred = [aligned_pred[s] for s in present if s != stem]
            rest_ref = np.sum(others_ref, axis=0)
            rest_pred = np.sum(others_pred, axis=0)
            remix[f"mute_{stem}"] = compute_sdr_db(rest_ref, rest_pred)
            remix[f"half_{stem}"] = compute_sdr_db(
                rest_ref + 0.5 * aligned_ref[stem],
                rest_pred + 0.5 * aligned_pred[stem],
            )
        remix["full_mix"] = compute_sdr_db(
            np.sum([aligned_ref[s] for s in present], axis=0),
            np.sum([aligned_pred[s] for s in present], axis=0),
        )
    return {
        "stems": per_stem,
        "remix_sdr_db": remix,
        "mean_sdr_db": float(np.mean(sdrs)) if sdrs else None,
        "mean_si_sdr_db": float(np.mean(si_sdrs)) if si_sdrs else None,
        "silent_stem_leak_dbfs": (
            float(np.mean(silent_leaks_dbfs)) if silent_leaks_dbfs else None
        ),
    }


def _run_overtone_cli(
    item: Dict[str, Any],
    base_dir: pathlib.Path,
    overtone_bin: pathlib.Path,
    default_subcommand: str,
    default_extra_args: Sequence[str],
    work_dir: pathlib.Path,
) -> Tuple[Dict[str, pathlib.Path], Optional[pathlib.Path], Optional[float], Optional[str], float]:
    audio_path = _resolve_path(base_dir, item.get("audio"))
    if audio_path is None or not audio_path.exists():
        raise FileNotFoundError(f"Missing input audio for clip '{item.get('id')}': {audio_path}")

    subcmd = item.get("subcommand", default_subcommand)
    extra_args = list(default_extra_args) + [str(x) for x in item.get("extra_args", [])]
    # An earlier six-stem run may have left piano/guitar files behind.
    # Never count them as predictions of a later four-stem run.
    prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", str(item.get("id", audio_path.stem)))
    work_dir.mkdir(parents=True, exist_ok=True)
    clip_out = pathlib.Path(tempfile.mkdtemp(prefix=prefix + "-", dir=work_dir))

    pred_stems: Dict[str, pathlib.Path] = {}
    pred_notes_path: Optional[pathlib.Path] = None

    if subcmd == "pipeline":
        cmd = [str(overtone_bin), "pipeline", str(audio_path), str(clip_out), *extra_args]
        stem_dir = clip_out / "stems"
        for s in ALL_STEM_NAMES:
            pred_stems[s] = stem_dir / f"{s}.wav"
        midi_stem = item.get("pred_midi_stem", "other")
        if midi_stem == "score":
            pred_notes_path = clip_out / "score.musicxml"
        else:
            pred_notes_path = clip_out / f"{midi_stem}.mid"
    elif subcmd == "separate":
        cmd = [str(overtone_bin), "separate", str(audio_path), str(clip_out), *extra_args]
        for s in ALL_STEM_NAMES:
            pred_stems[s] = clip_out / f"{s}.wav"
    elif subcmd == "transcribe":
        pred_notes_path = clip_out / "pred.mid"
        cmd = [str(overtone_bin), "transcribe", str(audio_path), str(pred_notes_path), *extra_args]
    elif subcmd == "score":
        pred_notes_path = clip_out / "score.musicxml"
        cmd = [str(overtone_bin), "score", str(audio_path), str(pred_notes_path), *extra_args]
    else:
        raise ValueError(f"Unsupported Overtone subcommand: {subcmd}")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed_sec = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Overtone command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    stdout_bpm, stdout_key = _parse_cli_stdout(proc.stdout)
    return pred_stems, pred_notes_path, stdout_bpm, stdout_key, elapsed_sec


def _parse_midi_range(spec: str) -> Tuple[int, int]:
    if spec.strip().lower() == "full":
        return 0, 127
    parts = spec.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid --midi-range '{spec}' (expected MIN:MAX or 'full')")
    lo, hi = int(parts[0]), int(parts[1])
    if not (0 <= lo <= hi <= 127):
        raise ValueError(f"Out-of-range --midi-range '{spec}'")
    return lo, hi


def evaluate_manifest(
    manifest_path: pathlib.Path,
    *,
    overtone_bin: Optional[pathlib.Path] = None,
    subcommand: str = "pipeline",
    extra_args: Sequence[str] = (),
    work_dir: Optional[pathlib.Path] = None,
    frame_hop_ms: float = 20.0,
    onset_tol_ms: float = 50.0,
    midi_min: int = 28,
    midi_max: int = 88,
    bpm_tol_frac: float = 0.04,
) -> Dict[str, Any]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = raw.get("clips", raw) if isinstance(raw, dict) else raw
    if not isinstance(clips, list):
        raise ValueError("Manifest must be a JSON list or an object containing 'clips'")
    base_dir = manifest_path.parent

    temp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    active_work_dir = work_dir
    if overtone_bin is not None and active_work_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="overtone_bench_")
        active_work_dir = pathlib.Path(temp_ctx.name)

    results: List[Dict[str, Any]] = []
    try:
        for idx, item in enumerate(clips):
            clip_id = str(item.get("id", f"clip_{idx:03d}"))
            audio_path = _resolve_path(base_dir, item.get("audio"))
            duration_sec = item.get("duration_sec")
            if duration_sec is None and audio_path is not None and audio_path.exists():
                duration_sec = wav_duration_sec(audio_path)

            ref_stems = {
                s: p
                for s, v in (item.get("ref_stems") or {}).items()
                if (p := _resolve_path(base_dir, v)) is not None
            }
            ref_notes_path = _resolve_path(
                base_dir, item.get("ref_midi") or item.get("ref_musicxml") or item.get("ref_notes")
            )
            ref_bpm = float(item["ref_bpm"]) if item.get("ref_bpm") is not None else None
            ref_key = item.get("ref_key")

            pred_stems: Dict[str, pathlib.Path] = {}
            pred_notes_path: Optional[pathlib.Path] = None
            pred_bpm: Optional[float] = float(item["pred_bpm"]) if item.get("pred_bpm") is not None else None
            pred_key: Optional[str] = item.get("pred_key")
            elapsed_sec: Optional[float] = (
                float(item["elapsed_sec"]) if item.get("elapsed_sec") is not None else None
            )

            if overtone_bin is not None and active_work_dir is not None:
                pred_stems, pred_notes_path, cli_bpm, cli_key, elapsed_sec = _run_overtone_cli(
                    item, base_dir, overtone_bin, subcommand, extra_args, active_work_dir
                )
                if pred_bpm is None:
                    pred_bpm = cli_bpm
                if pred_key is None:
                    pred_key = cli_key
            else:
                pred_stems = {
                    s: p
                    for s, v in (item.get("pred_stems") or {}).items()
                    if (p := _resolve_path(base_dir, v)) is not None
                }
                pred_notes_path = _resolve_path(
                    base_dir,
                    item.get("pred_midi") or item.get("pred_musicxml") or item.get("pred_notes"),
                )

            entry: Dict[str, Any] = {"id": clip_id, "audio_duration_sec": duration_sec}
            if ref_stems and pred_stems:
                sep = evaluate_stems(ref_stems, pred_stems)
                if sep:
                    entry["separation"] = sep

            ref_notes: Optional[List[NoteEvent]] = None
            pred_notes: Optional[List[NoteEvent]] = None
            if ref_notes_path is not None and ref_notes_path.exists():
                ref_notes, rn_bpm, rn_key = load_notes(ref_notes_path)
                if ref_bpm is None:
                    ref_bpm = rn_bpm
                if ref_key is None:
                    ref_key = rn_key
            if pred_notes_path is not None and pred_notes_path.exists():
                pred_notes, pn_bpm, pn_key = load_notes(pred_notes_path)
                if pred_bpm is None:
                    pred_bpm = pn_bpm
                if pred_key is None:
                    pred_key = pn_key

            if ref_notes is not None and pred_notes is not None:
                entry["transcription"] = {
                    "frame": compute_frame_metrics(ref_notes, pred_notes, frame_hop_ms, midi_min, midi_max),
                    "onset": compute_onset_metrics(ref_notes, pred_notes, onset_tol_ms, midi_min, midi_max),
                    "ref_note_count": len(_filter_notes(ref_notes, midi_min, midi_max)),
                    "pred_note_count": len(_filter_notes(pred_notes, midi_min, midi_max)),
                }

            bpm_m = compute_bpm_metrics(ref_bpm, pred_bpm, bpm_tol_frac)
            if bpm_m:
                entry["rhythm"] = bpm_m
            key_m = compute_key_metrics(ref_key, pred_key)
            if key_m:
                entry["harmony"] = key_m

            if elapsed_sec is not None:
                rtf = (
                    float(elapsed_sec) / float(duration_sec)
                    if (duration_sec is not None and duration_sec > 0.0)
                    else None
                )
                entry["performance"] = {"elapsed_sec": float(elapsed_sec), "rtf": rtf}

            results.append(entry)
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    summary = _aggregate_results(results)
    return {
        "config": {
            "mode": "cli" if overtone_bin is not None else "precomputed",
            "subcommand": subcommand if overtone_bin is not None else None,
            "frame_hop_ms": frame_hop_ms,
            "onset_tol_ms": onset_tol_ms,
            "midi_range": [midi_min, midi_max],
            "bpm_tol_frac": bpm_tol_frac,
        },
        "summary": summary,
        "clips": results,
    }


def _aggregate_results(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    stem_sdr: Dict[str, List[float]] = {s: [] for s in ALL_STEM_NAMES}
    remix_sdr: Dict[str, List[float]] = {}
    stem_si_sdr: Dict[str, List[float]] = {s: [] for s in ALL_STEM_NAMES}
    clip_mean_sdr: List[float] = []
    clip_mean_si_sdr: List[float] = []
    silent_leaks: List[float] = []

    frame_tp = frame_fp = frame_fn = 0
    onset_tp = onset_fp = onset_fn = 0
    has_transcription = False

    bpm_errs: List[float] = []
    bpm_exact: List[bool] = []
    bpm_oct: List[bool] = []
    key_exact: List[bool] = []
    key_rel: List[bool] = []
    elapsed_vals: List[float] = []
    rtf_vals: List[float] = []

    for r in results:
        sep = r.get("separation")
        if sep:
            for label, score in sep.get("remix_sdr_db", {}).items():
                if score is not None:
                    remix_sdr.setdefault(label, []).append(score)
            if sep.get("mean_sdr_db") is not None:
                clip_mean_sdr.append(sep["mean_sdr_db"])
            if sep.get("mean_si_sdr_db") is not None:
                clip_mean_si_sdr.append(sep["mean_si_sdr_db"])
            if sep.get("silent_stem_leak_dbfs") is not None:
                silent_leaks.append(sep["silent_stem_leak_dbfs"])
            for s, vals in sep.get("stems", {}).items():
                if vals.get("sdr_db") is not None:
                    stem_sdr[s].append(vals["sdr_db"])
                if vals.get("si_sdr_db") is not None:
                    stem_si_sdr[s].append(vals["si_sdr_db"])
        tr = r.get("transcription")
        if tr:
            has_transcription = True
            frame_tp += tr["frame"]["tp"]
            frame_fp += tr["frame"]["fp"]
            frame_fn += tr["frame"]["fn"]
            onset_tp += tr["onset"]["tp"]
            onset_fp += tr["onset"]["fp"]
            onset_fn += tr["onset"]["fn"]
        ry = r.get("rhythm")
        if ry:
            bpm_errs.append(ry["abs_error"])
            bpm_exact.append(ry["exact_hit"])
            bpm_oct.append(ry["octave_hit"])
        ha = r.get("harmony")
        if ha:
            key_exact.append(ha["exact_match"])
            key_rel.append(ha["relative_match"])
        pf = r.get("performance")
        if pf:
            elapsed_vals.append(pf["elapsed_sec"])
            if pf.get("rtf") is not None:
                rtf_vals.append(pf["rtf"])

    summary: Dict[str, Any] = {"num_clips": len(results)}
    if clip_mean_sdr or clip_mean_si_sdr or silent_leaks:
        active_stems = list(STEM_NAMES) + [
            s for s in OPTIONAL_STEM_NAMES if stem_sdr[s] or stem_si_sdr[s]
        ]
        summary["separation"] = {
            "remix_sdr_db": {k: float(np.mean(v)) for k, v in remix_sdr.items()},
            "mean_sdr_db": float(np.mean(clip_mean_sdr)) if clip_mean_sdr else None,
            "mean_si_sdr_db": float(np.mean(clip_mean_si_sdr)) if clip_mean_si_sdr else None,
            "silent_stem_leak_dbfs": (
                float(np.mean(silent_leaks)) if silent_leaks else None
            ),
            "per_stem_sdr_db": {
                s: (float(np.mean(stem_sdr[s])) if stem_sdr[s] else None)
                for s in active_stems
            },
            "per_stem_si_sdr_db": {
                s: (float(np.mean(stem_si_sdr[s])) if stem_si_sdr[s] else None)
                for s in active_stems
            },
        }
    if has_transcription:
        summary["transcription"] = {
            "frame": _prf(frame_tp, frame_fp, frame_fn),
            "onset": _prf(onset_tp, onset_fp, onset_fn),
        }
    if bpm_errs:
        summary["rhythm"] = {
            "mean_bpm_abs_error": float(np.mean(bpm_errs)),
            "exact_hit_rate": float(np.mean(bpm_exact)),
            "octave_hit_rate": float(np.mean(bpm_oct)),
        }
    if key_exact:
        summary["harmony"] = {
            "exact_match_rate": float(np.mean(key_exact)),
            "relative_match_rate": float(np.mean(key_rel)),
        }
    if elapsed_vals:
        summary["performance"] = {
            "total_elapsed_sec": float(np.sum(elapsed_vals)),
            "mean_rtf": float(np.mean(rtf_vals)) if rtf_vals else None,
        }
    return summary


def _fmt(val: Optional[float], spec: str = ".2f", suffix: str = "") -> str:
    return f"{val:{spec}}{suffix}" if val is not None else "n/a"


def render_markdown(report: Dict[str, Any]) -> str:
    cfg = report["config"]
    summ = report["summary"]
    lines: List[str] = [
        "# Overtone Benchmark Report",
        "",
        f"- Mode: `{cfg['mode']}`"
        + (f" (`{cfg['subcommand']}`)" if cfg.get("subcommand") else ""),
        f"- Clips: {summ['num_clips']}",
        f"- Transcription config: hop={cfg['frame_hop_ms']:.1f} ms, onset_tol={cfg['onset_tol_ms']:.1f} ms, MIDI {cfg['midi_range'][0]}–{cfg['midi_range'][1]}",
        "",
    ]

    if "separation" in summ:
        sep = summ["separation"]
        lines.extend([
            "## Separation",
            "",
            "| Stem | SDR (dB) | SI-SDR (dB) |",
            "| --- | ---: | ---: |",
        ])
        reported_stems = list(STEM_NAMES) + [
            s
            for s in OPTIONAL_STEM_NAMES
            if s in sep["per_stem_sdr_db"] or s in sep["per_stem_si_sdr_db"]
        ]
        for s in reported_stems:
            lines.append(
                f"| {s} | {_fmt(sep['per_stem_sdr_db'].get(s))} | {_fmt(sep['per_stem_si_sdr_db'].get(s))} |"
            )
        lines.append(
            f"| **Mean** | **{_fmt(sep.get('mean_sdr_db'))}** | **{_fmt(sep.get('mean_si_sdr_db'))}** |"
        )
        lines.append("")

        for label, score in sep.get("remix_sdr_db", {}).items():
            lines.append(f"- {label.replace('_', ' ').capitalize()} SDR {_fmt(score)} dB")
        if sep.get("silent_stem_leak_dbfs") is not None:
            lines.append(
                f"- Silent stem leak {_fmt(sep.get('silent_stem_leak_dbfs'))} dBFS (lower is better)"
            )
        lines.append("")

    if "transcription" in summ:
        tr = summ["transcription"]
        lines.extend([
            "## Transcription",
            "",
            "| Metric | Precision | Recall | F1 | TP / FP / FN |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for label, key in (("Frame", "frame"), ("Onset", "onset")):
            m = tr[key]
            lines.append(
                f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                f"{m['tp']} / {m['fp']} / {m['fn']} |"
            )
        lines.append("")

    if "rhythm" in summ or "harmony" in summ or "performance" in summ:
        lines.extend([
            "## Rhythm, Harmony & Performance",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
        ])
        if "rhythm" in summ:
            ry = summ["rhythm"]
            lines.append(f"| Mean BPM |error| | {ry['mean_bpm_abs_error']:.2f} |")
            lines.append(f"| BPM exact hit (±4%) | {ry['exact_hit_rate'] * 100.0:.1f}% |")
            lines.append(f"| BPM octave hit (±4%, 0.5x/1x/2x) | {ry['octave_hit_rate'] * 100.0:.1f}% |")
        if "harmony" in summ:
            ha = summ["harmony"]
            lines.append(f"| Key exact match | {ha['exact_match_rate'] * 100.0:.1f}% |")
            lines.append(f"| Key relative match | {ha['relative_match_rate'] * 100.0:.1f}% |")
        if "performance" in summ:
            pf = summ["performance"]
            lines.append(f"| Total elapsed (s) | {pf['total_elapsed_sec']:.3f} |")
            lines.append(f"| Mean RTF | {_fmt(pf.get('mean_rtf'), '.3f')} |")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _synth_tone(freq_hz: float, sr: int, dur_sec: float, amp: float = 0.4) -> np.ndarray:
    t = np.arange(int(round(sr * dur_sec)), dtype=np.float64) / float(sr)
    sig = amp * np.sin(2.0 * np.pi * freq_hz * t)
    return np.vstack([sig, 0.9 * sig])


def run_self_test() -> Dict[str, Any]:
    """Run deterministic synthetic checks over all metric and parser paths."""
    sr = 16000
    dur = 2.0
    rng = np.random.default_rng(12345)

    with tempfile.TemporaryDirectory(prefix="overtone_eval_selftest_") as tmp:
        root = pathlib.Path(tmp)
        ref_dir = root / "ref"
        pred_dir = root / "pred"
        ref_dir.mkdir()
        pred_dir.mkdir()

        vocals = _synth_tone(440.0, sr, dur, 0.35)
        bass = _synth_tone(110.0, sr, dur, 0.40)
        drums = np.zeros_like(vocals)
        for beat in (0.0, 0.5, 1.0, 1.5):
            idx = int(beat * sr)
            drums[:, idx : idx + 200] = 0.35 * np.exp(-np.arange(200) / 40.0)[None, :]
        other = _synth_tone(330.0, sr, dur, 0.25)
        mix = np.clip(vocals + bass + drums + other, -0.99, 0.99)
        write_wav_pcm16(root / "mix.wav", mix, sr)

        ref_map = {"vocals": vocals, "bass": bass, "drums": drums, "other": other}
        pred_map = {
            "vocals": vocals.copy(),  # near-perfect match (PCM16 rounding only)
            "bass": 0.5 * bass,  # pure scale change: SI-SDR >> SDR
            "drums": drums + rng.normal(0.0, 0.002, drums.shape),
            "other": other + rng.normal(0.0, 0.05, other.shape),
        }
        for name in STEM_NAMES:
            write_wav_pcm16(ref_dir / f"{name}.wav", ref_map[name], sr)
            write_wav_pcm16(pred_dir / f"{name}.wav", pred_map[name], sr)

        ref_notes = [
            NoteEvent(0.00, 0.40, 40),
            NoteEvent(0.50, 0.90, 64),
            NoteEvent(1.00, 1.40, 67),
            NoteEvent(1.50, 1.90, 20),  # out of MIDI 28..88 range
        ]
        pred_notes = [
            NoteEvent(0.03, 0.40, 40),  # +30 ms -> matches within 50 ms
            NoteEvent(0.58, 0.90, 64),  # +80 ms -> onset miss, partial frame overlap
            NoteEvent(1.00, 1.40, 67),  # exact match
            NoteEvent(1.20, 1.35, 72),  # extra false positive
        ]
        write_smf_type0(ref_dir / "notes.mid", ref_notes, bpm=120.0)
        write_smf_type0(pred_dir / "notes.mid", pred_notes, bpm=240.0)  # octave hit

        manifest = {
            "clips": [
                {
                    "id": "synth_selftest",
                    "audio": "mix.wav",
                    "ref_stems": {s: f"ref/{s}.wav" for s in STEM_NAMES},
                    "pred_stems": {s: f"pred/{s}.wav" for s in STEM_NAMES},
                    "ref_midi": "ref/notes.mid",
                    "pred_midi": "pred/notes.mid",
                    "ref_key": "C major",
                    "pred_key": "A minor",
                    "elapsed_sec": 0.40,
                }
            ]
        }
        mpath = root / "manifest.json"
        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        report = evaluate_manifest(mpath, frame_hop_ms=20.0, onset_tol_ms=50.0, midi_min=28, midi_max=88)
        clip = report["clips"][0]
        sep = clip["separation"]["stems"]
        assert sep["vocals"]["sdr_db"] > 60.0, f"Unexpected vocals SDR: {sep['vocals']}"
        assert sep["bass"]["sdr_db"] < 7.0 and sep["bass"]["si_sdr_db"] > 60.0, (
            f"Expected scale invariance on bass: {sep['bass']}"
        )
        assert sep["drums"]["sdr_db"] > sep["other"]["sdr_db"], "Expected drums SDR > other SDR"

        onset = clip["transcription"]["onset"]
        assert (onset["tp"], onset["fp"], onset["fn"]) == (2, 2, 1), f"Unexpected onset counts: {onset}"
        assert clip["transcription"]["ref_note_count"] == 3, "Out-of-range note should be filtered"

        rhythm = clip["rhythm"]
        assert not rhythm["exact_hit"] and rhythm["octave_hit"], f"Unexpected rhythm result: {rhythm}"
        harmony = clip["harmony"]
        assert not harmony["exact_match"] and harmony["relative_match"], f"Unexpected key result: {harmony}"
        assert abs(clip["performance"]["rtf"] - 0.2) < 1e-6, f"Unexpected RTF: {clip['performance']}"

        # Verify optional 6-stem (guitar/piano) evaluation and aggregation.
        guitar = _synth_tone(196.0, sr, dur, 0.25)
        piano = _synth_tone(523.25, sr, dur, 0.22)
        ref6_dir = root / "ref6"
        pred6_dir = root / "pred6"
        for name, sig in (
            ("vocals", vocals),
            ("bass", bass),
            ("drums", drums),
            ("other", other),
            ("guitar", guitar),
            ("piano", piano),
        ):
            write_wav_pcm16(ref6_dir / f"{name}.wav", sig, sr)
            pred_sig = sig + rng.normal(0.0, 0.005, sig.shape) if name in OPTIONAL_STEM_NAMES else sig
            write_wav_pcm16(pred6_dir / f"{name}.wav", pred_sig, sr)
        manifest6 = {
            "clips": [
                {
                    "id": "synth_selftest_6s",
                    "audio": "mix.wav",
                    "ref_stems": {s: f"ref6/{s}.wav" for s in ALL_STEM_NAMES},
                    "pred_stems": {s: f"pred6/{s}.wav" for s in ALL_STEM_NAMES},
                }
            ]
        }
        mpath6 = root / "manifest6.json"
        mpath6.write_text(json.dumps(manifest6, indent=2), encoding="utf-8")
        report6 = evaluate_manifest(mpath6)
        sep6 = report6["summary"]["separation"]
        assert "guitar" in sep6["per_stem_sdr_db"] and "piano" in sep6["per_stem_sdr_db"], (
            f"Expected optional 6-stem keys in summary: {sep6}"
        )
        assert sep6["per_stem_sdr_db"]["guitar"] > 20.0 and sep6["per_stem_sdr_db"]["piano"] > 20.0
        expected_4s_remix = {
            "mute_vocals",
            "half_vocals",
            "mute_bass",
            "half_bass",
            "mute_drums",
            "half_drums",
            "mute_other",
            "half_other",
            "full_mix",
        }
        expected_6s_remix = expected_4s_remix | {
            "mute_guitar",
            "half_guitar",
            "mute_piano",
            "half_piano",
        }
        assert set(report["summary"]["separation"]["remix_sdr_db"]) == expected_4s_remix, (
            f"Unexpected 4-stem remix keys: {set(report['summary']['separation']['remix_sdr_db'])}"
        )
        assert report["summary"]["separation"]["silent_stem_leak_dbfs"] is None
        assert set(sep6["remix_sdr_db"]) == expected_6s_remix, (
            f"Unexpected 6-stem remix keys: {set(sep6['remix_sdr_db'])}"
        )
        assert sep6["remix_sdr_db"]["mute_guitar"] > 20.0
        assert sep6["remix_sdr_db"]["half_piano"] > 20.0
        assert sep6["remix_sdr_db"]["mute_bass"] > 20.0
        assert sep6["remix_sdr_db"]["mute_drums"] > 20.0
        write_wav_pcm16(ref_dir / "combined.wav", other + guitar + piano, sr)
        refs = {s: ref6_dir / f"{s}.wav" for s in STEM_NAMES}
        refs["other"] = ref_dir / "combined.wav"
        folded = evaluate_stems(refs, {s: ref6_dir / f"{s}.wav" for s in ALL_STEM_NAMES})
        assert folded["stems"]["other"]["sdr_db"] > 60
        assert set(folded["remix_sdr_db"]) == expected_4s_remix
        assert folded["remix_sdr_db"]["mute_vocals"] > 60
        assert folded["remix_sdr_db"]["mute_bass"] > 60
        assert folded["remix_sdr_db"]["mute_drums"] > 60
        assert folded["remix_sdr_db"]["mute_other"] > 60
        md6 = render_markdown(report6)
        assert "| guitar |" in md6 and "| piano |" in md6, f"Missing 6-stem rows in markdown:\n{md6}"
        assert "Mute guitar SDR" in md6 and "Half piano SDR" in md6, (
            f"Missing per-stem remix rows in markdown:\n{md6}"
        )

        # Verify silent-stem leakage metric (lower dBFS is better).
        silent_ref_dir = root / "silent_ref"
        leaky_pred_dir = root / "leaky_pred"
        clean_pred_dir = root / "clean_pred"
        for name in ALL_STEM_NAMES:
            if name == "guitar":
                write_wav_pcm16(silent_ref_dir / f"{name}.wav", np.zeros_like(vocals), sr)
                write_wav_pcm16(leaky_pred_dir / f"{name}.wav", _synth_tone(196.0, sr, dur, 0.01), sr)
                write_wav_pcm16(clean_pred_dir / f"{name}.wav", np.zeros_like(vocals), sr)
            elif name == "piano":
                write_wav_pcm16(silent_ref_dir / f"{name}.wav", np.zeros_like(vocals), sr)
                write_wav_pcm16(leaky_pred_dir / f"{name}.wav", np.zeros_like(vocals), sr)
                write_wav_pcm16(clean_pred_dir / f"{name}.wav", np.zeros_like(vocals), sr)
            else:
                sig = {"vocals": vocals, "bass": bass, "drums": drums, "other": other}[name]
                write_wav_pcm16(silent_ref_dir / f"{name}.wav", sig, sr)
                write_wav_pcm16(leaky_pred_dir / f"{name}.wav", sig, sr)
                write_wav_pcm16(clean_pred_dir / f"{name}.wav", sig, sr)
        leaky_eval = evaluate_stems(
            {s: silent_ref_dir / f"{s}.wav" for s in ALL_STEM_NAMES},
            {s: leaky_pred_dir / f"{s}.wav" for s in ALL_STEM_NAMES},
        )
        clean_eval = evaluate_stems(
            {s: silent_ref_dir / f"{s}.wav" for s in ALL_STEM_NAMES},
            {s: clean_pred_dir / f"{s}.wav" for s in ALL_STEM_NAMES},
        )
        assert leaky_eval["silent_stem_leak_dbfs"] is not None
        assert clean_eval["silent_stem_leak_dbfs"] is not None
        assert clean_eval["silent_stem_leak_dbfs"] < leaky_eval["silent_stem_leak_dbfs"]
        assert clean_eval["silent_stem_leak_dbfs"] < -110.0
        assert leaky_eval["stems"]["guitar"]["sdr_db"] is None
        manifest_leak = {
            "clips": [
                {
                    "id": "leak_check",
                    "audio": "mix.wav",
                    "ref_stems": {s: f"silent_ref/{s}.wav" for s in ALL_STEM_NAMES},
                    "pred_stems": {s: f"leaky_pred/{s}.wav" for s in ALL_STEM_NAMES},
                }
            ]
        }
        mpath_leak = root / "manifest_leak.json"
        mpath_leak.write_text(json.dumps(manifest_leak, indent=2), encoding="utf-8")
        report_leak = evaluate_manifest(mpath_leak)
        assert report_leak["summary"]["separation"]["silent_stem_leak_dbfs"] is not None
        md_leak = render_markdown(report_leak)
        assert "Silent stem leak" in md_leak, f"Missing silent stem leak in markdown:\n{md_leak}"

        # Verify MusicXML parsing with <chord/> and <tie>.
        xml_path = root / "sample.musicxml"
        xml_path.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths><mode>major</mode></key>
      </attributes>
      <direction><sound tempo="120"/></direction>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>4</duration><tie type="start"/><voice>1</voice>
      </note>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>4</duration><tie type="stop"/><voice>1</voice>
      </note>
      <note>
        <chord/>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>4</duration><voice>1</voice>
      </note>
    </measure>
  </part>
</score-partwise>
""",
            encoding="utf-8",
        )
        x_notes, x_bpm, x_key = parse_musicxml(xml_path)
        assert len(x_notes) == 2 and x_bpm == 120.0 and x_key == "C major", (x_notes, x_bpm, x_key)
        assert abs(x_notes[0].offset - 1.0) < 1e-6 and x_notes[0].pitch == 60
        assert abs(x_notes[1].onset - 0.5) < 1e-6 and x_notes[1].pitch == 64

    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate Overtone separation, transcription, tempo, and key.")
    p.add_argument("--manifest", type=pathlib.Path, help="Path to benchmark manifest JSON.")
    p.add_argument("--overtone-bin", type=pathlib.Path, help="Path to overtone executable for CLI mode.")
    p.add_argument(
        "--subcommand",
        choices=("pipeline", "separate", "transcribe", "score"),
        default="pipeline",
        help="Overtone subcommand when --overtone-bin is provided.",
    )
    p.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra flag forwarded to Overtone CLI (repeatable).",
    )
    p.add_argument("--work-dir", type=pathlib.Path, help="Directory for CLI outputs (temp dir if omitted).")
    p.add_argument("--frame-hop-ms", type=float, default=20.0)
    p.add_argument("--onset-tol-ms", type=float, default=50.0)
    p.add_argument("--midi-range", default="28:88", help="Inclusive MIN:MAX or 'full'.")
    p.add_argument("--bpm-tol-frac", type=float, default=0.04)
    p.add_argument("--out-json", type=pathlib.Path, help="Write JSON report to path.")
    p.add_argument("--out-md", type=pathlib.Path, help="Write Markdown report to path.")
    p.add_argument("--self-test", action="store_true", help="Run deterministic synthetic self-test.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    passthrough: List[str] = []
    if "--" in raw_argv:
        sep_idx = raw_argv.index("--")
        passthrough = raw_argv[sep_idx + 1 :]
        raw_argv = raw_argv[:sep_idx]
    args = build_parser().parse_args(raw_argv)
    if args.self_test:
        report = run_self_test()
    else:
        if args.manifest is None:
            raise SystemExit("Either --manifest or --self-test is required.")
        midi_min, midi_max = _parse_midi_range(args.midi_range)
        report = evaluate_manifest(
            args.manifest,
            overtone_bin=args.overtone_bin,
            subcommand=args.subcommand,
            extra_args=list(args.extra_arg) + passthrough,
            work_dir=args.work_dir,
            frame_hop_ms=args.frame_hop_ms,
            onset_tol_ms=args.onset_tol_ms,
            midi_min=midi_min,
            midi_max=midi_max,
            bpm_tol_frac=args.bpm_tol_frac,
        )

    md = render_markdown(report)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(md, end="")
    if args.self_test:
        print("SELF-TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

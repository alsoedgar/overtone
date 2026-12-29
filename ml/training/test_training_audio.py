"""Run offline with python -m unittest ml.training.test_training_audio."""

import importlib.util
import inspect
import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Message
from unittest import mock

import numpy as np

if __package__:
    from . import prepare_multi_instrument as pmi
    from .training_audio import (
        accumulation_weight,
        crop_start,
        note_events_with_bends,
        note_intervals,
        output_frames,
        pitch_bend_curves,
        read_crop,
        remix_batch,
        resolve_splits,
    )
else:
    import prepare_multi_instrument as pmi
    from training_audio import (
        accumulation_weight,
        crop_start,
        note_events_with_bends,
        note_intervals,
        output_frames,
        pitch_bend_curves,
        read_crop,
        remix_batch,
        resolve_splits,
    )

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_MIDO = importlib.util.find_spec("mido") is not None


class ArrayFile:
    """In-memory stand-in for soundfile.SoundFile."""

    def __init__(self, data, rate):
        self.data = data
        self.frames = len(data)
        self.samplerate = rate
        self.name = "test"

    def seek(self, offset):
        self.offset = offset

    def read(self, size, dtype, always_2d):
        self.requested = size
        return self.data[self.offset : self.offset + size].astype(dtype)


class TrainingAudioTest(unittest.TestCase):
    def test_partial_accumulation_group(self):
        weights = [accumulation_weight(i, 4, 19, 3) for i in range(5)]
        np.testing.assert_allclose(weights, [1/3, 1/3, 1/3, 4/7, 3/7])
        self.assertEqual(accumulation_weight(5, 4, 21, 5), 1)

    def test_recording_coverage(self):
        starts = [crop_start(300, 80, i, 3, training=False) for i in range(3)]
        self.assertEqual(starts, [10, 110, 210])
        for i in range(4):
            n = crop_start(300, 100, i, 4, training=True)
            self.assertTrue(50 * i <= n <= 50 * (i + 1))
            self.assertEqual(crop_start(80, 100, i, 4, training=True), 0)

    def test_pedal_release_reattack_and_channel_isolation(self):
        events = note_intervals([
            Message(type="note_on", channel=0, time=0, note=60, velocity=90),
            Message(type="note_on", channel=1, time=1, note=60, velocity=90),
            Message(type="control_change", channel=0, time=0, control=64, value=64),
            Message(type="note_off", channel=1, time=1, note=60),
            Message(type="note_off", channel=0, time=1, note=60),
            Message(type="note_on", channel=0, time=1, note=60, velocity=80),
            Message(type="note_on", channel=0, time=1, note=60, velocity=0),
            Message(type="control_change", channel=0, time=1, control=64, value=63),
            Message(type="end_of_track", time=1),
        ])
        self.assertEqual(events, [(1, 2, 60), (0, 4, 60), (4, 6, 60)])

    def test_official_test_split_is_not_validation(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            self.assertEqual(resolve_splits(base), (base, None))
            for folder in ("train", "test"):
                (base / folder).mkdir()
            self.assertEqual(resolve_splits(base), (base / "train", None))
            (base / "val").mkdir()
            self.assertEqual(resolve_splits(base), (base / "train", base / "val"))

    def test_aligned_windows(self):
        data = np.random.default_rng(0).normal(size=(18000, 2))
        for rate in (44100, 22050, 48000):
            f = ArrayFile(data, 44100)
            full = read_crop(f, rate, 0, output_frames(f, rate))
            cut = read_crop(f, rate, 987, 4200)
            np.testing.assert_allclose(cut, full[:, 987:5187])
            self.assertLess(f.requested, len(data) / 2)
            mono = read_crop(f, rate, 987, 4200, mono=True)
            np.testing.assert_allclose(mono[0], cut.mean(axis=0), atol=1e-6)

    def test_alias_suppression(self):
        t = np.arange(44100) / 44100
        signals = np.sin(2 * np.pi * t[:, None] * [440, 16000])
        low, high = read_crop(ArrayFile(signals, 44100), 22050, 100, 20000)
        np.testing.assert_allclose(low, signals[200:40200:2, 0], atol=2e-4)
        self.assertLess(np.abs(high).max(), 1e-3)

    def test_mono_padding_and_bad_recordings(self):
        clip = ArrayFile(np.ones((100, 1)), 44100)
        result = read_crop(clip, 22050, 0, 80)
        np.testing.assert_allclose(result[:, :50], 1, atol=1e-6)
        np.testing.assert_array_equal(result[:, 50:], 0)
        clip.data[12] = np.nan
        with self.assertRaises(ValueError):
            read_crop(clip, 22050, 0, 80)

    def test_remix_labels_and_headroom(self):
        for count in (4, 6):
            # Every stem has a unique impulse position across the batch.
            stems = np.tile(np.eye(count, dtype=np.float32)[None, :, None, :], (32, 1, 2, 1))
            mix, targets = remix_batch(stems * 2, np.random.default_rng(42))
            np.testing.assert_allclose(targets.sum(axis=1), mix, atol=1e-6)
            self.assertLessEqual(np.abs(mix).max(), 1)
            self.assertTrue(np.all(targets[stems == 0] == 0))
            self.assertTrue(np.any(np.max(np.abs(targets[:, 3]), axis=(1, 2)) == 0))
            self.assertTrue(np.all(np.max(np.abs(mix), axis=(1, 2)) > 0))
            self.assertEqual(mix.dtype, np.float32)

    def test_pitch_bend_curves_and_rpn_range(self):
        msgs = [
            Message(type="pitchwheel", channel=0, time=0.0, pitch=4096),   # +1.0 st (default ±2)
            Message(type="pitchwheel", channel=1, time=0.5, pitch=-8192),  # -2.0 st
            # Set RPN 0/0 pitch bend range to 12 semitones on channel 0.
            Message(type="control_change", channel=0, time=0.5, control=101, value=0),
            Message(type="control_change", channel=0, time=0.0, control=100, value=0),
            Message(type="control_change", channel=0, time=0.0, control=6, value=12),
            Message(type="pitchwheel", channel=0, time=0.5, pitch=4096),   # +6.0 st
        ]
        curves = pitch_bend_curves(msgs)
        self.assertEqual(set(curves.keys()), {0, 1})
        self.assertAlmostEqual(curves[0][0][0], 0.0)
        self.assertAlmostEqual(curves[0][0][1], 1.0, places=5)
        self.assertAlmostEqual(curves[0][1][0], 1.5)
        self.assertAlmostEqual(curves[0][1][1], 6.0, places=5)
        self.assertAlmostEqual(curves[1][0][0], 0.5)
        self.assertAlmostEqual(curves[1][0][1], -2.0, places=5)

    def test_note_events_with_bends_tracking_pedal_and_reset(self):
        # 1/3 semitone = +33.3 cents -> pitchwheel = 8192 * (1/3) / 2 = 1365.33 -> 1365.
        msgs = [
            Message(type="note_on", channel=0, time=0.0, note=60, velocity=90),
            Message(type="note_on", channel=1, time=0.0, note=64, velocity=90),
            Message(type="control_change", channel=0, time=0.1, control=64, value=127),
            Message(type="note_off", channel=0, time=0.1, note=60),  # sustained by CC64
            Message(type="pitchwheel", channel=0, time=0.1, pitch=1365),  # +1/3 st on ch 0 only
            Message(type="control_change", channel=0, time=0.2, control=64, value=0),
            Message(type="note_off", channel=1, time=0.0, note=64),
            Message(type="pitchwheel", channel=0, time=0.1, pitch=0),  # reset to 0
            Message(type="note_on", channel=0, time=0.0, note=62, velocity=90),
            Message(type="note_off", channel=0, time=0.2, note=62),
        ]
        # Existing note_intervals signature/values must remain unchanged.
        self.assertEqual(
            [(round(s, 3), round(e, 3), p) for s, e, p in note_intervals(msgs)],
            [(0.0, 0.5, 60), (0.0, 0.5, 64), (0.6, 0.8, 62)],
        )
        events = note_events_with_bends(msgs)
        self.assertEqual(len(events), 3)
        s0, e0, p0, c0 = events[0]
        self.assertEqual(p0, 60)
        self.assertAlmostEqual(s0, 0.0)
        self.assertAlmostEqual(e0, 0.5)
        self.assertAlmostEqual(c0[0][1], 0.0)
        self.assertAlmostEqual(c0[1][0], 0.3)
        self.assertAlmostEqual(c0[1][1], 1365.0 / 8192.0 * 2.0, places=5)
        self.assertAlmostEqual(c0[-1][0], 0.5)
        self.assertAlmostEqual(c0[-1][1], c0[1][1], places=5)
        # Channel 1 note must be completely unaffected by channel 0 pitchwheel.
        _, _, p1, c1 = events[1]
        self.assertEqual(p1, 64)
        self.assertTrue(all(abs(b) < 1e-9 for _, b in c1))
        # Note after pitchwheel reset starts cleanly at 0.0 semitones.
        _, _, p2, c2 = events[2]
        self.assertEqual(p2, 62)
        self.assertTrue(all(abs(b) < 1e-9 for _, b in c2))


class MultiInstrumentPrepTest(unittest.TestCase):
    @staticmethod
    def _build_mixed_smf_bytes(tpq: int = 480) -> bytes:
        # Format 0 SMF containing tempo, time_sig, melodic notes (ch 0, 1, 10),
        # CC64 sustain + pitchwheel on ch 0, and GM drum notes on ch 9.
        track = bytearray()
        def add(delta: int, payload: bytes) -> None:
            track.extend(pmi._encode_vlq(delta))
            track.extend(payload)

        add(0, b"\xFF\x51\x03\x07\xA1\x20")          # set_tempo 500000 us (120 BPM)
        add(0, b"\xFF\x58\x04\x04\x02\x18\x08")      # time_signature 4/4
        add(0, bytes([0xB0, 64, 127]))               # ch 0 CC64 on
        add(0, bytes([0xE0, 0x00, 0x50]))            # ch 0 pitchwheel (+2048)
        add(0, bytes([0x90, 60, 90]))                # ch 0 note_on C4
        add(0, bytes([0x99, 36, 110]))               # ch 9 DRUM kick note_on
        add(120, bytes([0x91, 64, 85]))              # ch 1 note_on E4
        add(120, bytes([0x89, 36, 0]))               # ch 9 DRUM kick note_off
        add(0, bytes([0x9A, 67, 80]))                # ch 10 note_on G4
        add(120, bytes([0x99, 38, 100]))             # ch 9 DRUM snare note_on
        add(120, bytes([0x80, 60, 0]))               # ch 0 note_off C4
        add(0, bytes([0x81, 64, 0]))                 # ch 1 note_off E4
        add(0, bytes([0x8A, 67, 0]))                 # ch 10 note_off G4
        add(0, bytes([0x89, 38, 0]))                 # ch 9 DRUM snare note_off
        add(0, bytes([0xB0, 64, 0]))                 # ch 0 CC64 off
        add(0, b"\xFF\x2F\x00")                      # end_of_track
        header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
        body = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
        return header + body

    @staticmethod
    def _parse_smf_events(mid_path: Path):
        """Minimal pure-Python SMF event inspector returning (tick, kind, ch, data)."""
        raw = mid_path.read_bytes()
        hdr_len, _fmt, n_tracks, tpq = struct.unpack(">IHHH", raw[4:14])
        pos = 8 + hdr_len
        out = []
        for _ in range(n_tracks):
            chunk_len = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
            cur = pos + 8
            end = cur + chunk_len
            tick = 0
            running = 0
            while cur < end:
                delta, cur = pmi._decode_vlq(raw, cur)
                tick += delta
                b = raw[cur]
                if b == 0xFF:
                    mtype = raw[cur + 1]
                    mlen, cur = pmi._decode_vlq(raw, cur + 2)
                    out.append((tick, f"meta_{mtype:02x}", None, raw[cur : cur + mlen]))
                    cur += mlen
                elif b in (0xF0, 0xF7):
                    slen, cur = pmi._decode_vlq(raw, cur + 1)
                    cur += slen
                else:
                    if b & 0x80:
                        running = b
                        cur += 1
                    hi = running & 0xF0
                    ch = running & 0x0F
                    n_data = 1 if hi in (0xC0, 0xD0) else 2
                    data = raw[cur : cur + n_data]
                    cur += n_data
                    out.append((tick, f"{hi:02x}", ch, data))
            pos = end
        return tpq, out

    def _verify_strip_midi_drums(self, force_no_mido: bool):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "track001_raw.mid"
            dst = Path(td) / "track001.mid"
            src.write_bytes(self._build_mixed_smf_bytes())
            if force_no_mido:
                with mock.patch.object(pmi, "_mido", None):
                    removed = pmi.strip_midi_drums(src, dst)
            else:
                removed = pmi.strip_midi_drums(src, dst)
            self.assertEqual(removed, 4)
            tpq, events = self._parse_smf_events(dst)
            self.assertEqual(tpq, 480)
            # Zero channel 9 note events remain.
            drum_notes = [e for e in events if e[1] in ("80", "90") and e[2] == 9]
            self.assertEqual(drum_notes, [])
            # Melodic notes on ch 0, 1, 10 preserved with exact ticks.
            note_ons = {(e[0], e[2], e[3][0]) for e in events if e[1] == "90"}
            self.assertEqual(note_ons, {(0, 0, 60), (120, 1, 64), (240, 10, 67)})
            note_offs = {(e[0], e[2], e[3][0]) for e in events if e[1] == "80"}
            self.assertEqual(note_offs, {(480, 0, 60), (480, 1, 64), (480, 10, 67)})
            # Tempo, time_sig, CC64, and pitchwheel preserved.
            kinds = {e[1] for e in events}
            self.assertIn("meta_51", kinds)
            self.assertIn("meta_58", kinds)
            self.assertIn("b0", kinds)
            self.assertIn("e0", kinds)

    def test_strip_midi_drums_smf_fallback(self):
        self._verify_strip_midi_drums(force_no_mido=True)

    @unittest.skipUnless(HAS_MIDO, "mido not installed")
    def test_strip_midi_drums_mido(self):
        self._verify_strip_midi_drums(force_no_mido=False)

    def _verify_musicnet_csv_to_midi(self, force_no_mido: bool):
        sr = 44100
        rows = [
            "start_time,end_time,instrument,note,start_beat,end_beat,note_value",
            f"0,{sr // 2},1,60,0.0,1.0,Quarter",          # 0.00s - 0.50s, piano C4
            f"{sr // 4},{sr},41,69,0.5,2.0,Dotted",        # 0.25s - 1.00s, violin A4
            # Add 9 more instruments to confirm channel 9 is never assigned.
            *[
                f"{sr // 2},{sr},{inst},{50 + i},1.0,2.0,Quarter"
                for i, inst in enumerate((2, 3, 4, 5, 6, 7, 8, 9, 10))
            ],
        ]
        with tempfile.TemporaryDirectory() as td:
            src_csv = Path(td) / "1727.csv"
            dst_mid = Path(td) / "1727.mid"
            src_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
            if force_no_mido:
                with mock.patch.object(pmi, "_mido", None):
                    written = pmi.musicnet_csv_to_midi(src_csv, dst_mid, source_sr=sr)
            else:
                written = pmi.musicnet_csv_to_midi(src_csv, dst_mid, source_sr=sr)
            self.assertEqual(written, 11)
            tpq, events = self._parse_smf_events(dst_mid)
            # Default BPM=120 -> 2 beats/sec -> ticks_per_sec = 2 * tpq.
            tps = 2.0 * float(tpq)
            channels = {e[2] for e in events if e[1] in ("80", "90")}
            self.assertNotIn(9, channels)
            self.assertEqual(len(channels), 11)
            # Verify exact start/end timings for C4 (60) and A4 (69).
            starts = {e[3][0]: e[0] / tps for e in events if e[1] == "90"}
            ends = {e[3][0]: e[0] / tps for e in events if e[1] == "80"}
            self.assertAlmostEqual(starts[60], 0.0, places=3)
            self.assertAlmostEqual(ends[60], 0.5, places=3)
            self.assertAlmostEqual(starts[69], 0.25, places=3)
            self.assertAlmostEqual(ends[69], 1.0, places=3)

    def test_musicnet_csv_to_midi_smf_fallback(self):
        self._verify_musicnet_csv_to_midi(force_no_mido=True)

    @unittest.skipUnless(HAS_MIDO, "mido not installed")
    def test_musicnet_csv_to_midi_mido(self):
        self._verify_musicnet_csv_to_midi(force_no_mido=False)

    def test_write_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "data"
            (root / "a").mkdir(parents=True)
            (root / "b").mkdir(parents=True)
            for name in ("song1", "song2"):
                (root / "a" / f"{name}.wav").write_bytes(b"RIFF")
                (root / "a" / f"{name}.mid").write_bytes(b"MThd")
            # Duplicate stem in subdir b tests collision-safe clip IDs.
            (root / "b" / "song1.wav").write_bytes(b"RIFF")
            (root / "b" / "song1.mid").write_bytes(b"MThd")
            # Unpaired wav should be ignored.
            (root / "b" / "orphan.wav").write_bytes(b"RIFF")

            out_json = Path(td) / "manifests" / "eval.json"
            count = pmi.write_manifest(root, out_json)
            self.assertEqual(count, 3)
            doc = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("clips", doc)
            self.assertEqual(len(doc["clips"]), 3)
            ids = [c["id"] for c in doc["clips"]]
            self.assertEqual(len(ids), len(set(ids)))
            for clip in doc["clips"]:
                self.assertTrue(Path(clip["audio"]).is_file())
                self.assertTrue(Path(clip["ref_midi"]).is_file())

            out_limited = Path(td) / "manifests" / "eval_limit.json"
            self.assertEqual(pmi.write_manifest(root, out_limited, limit=2), 2)
            doc_lim = json.loads(out_limited.read_text(encoding="utf-8"))
            self.assertEqual(len(doc_lim["clips"]), 2)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TorchTrainerMathTest(unittest.TestCase):
    def test_selection_balances_datasets_and_onsets(self):
        import torch
        if __package__:
            from . import train_transcriber_onnx as tr
        else:
            import train_transcriber_onnx as tr
        good = [[100, 0, 0], [100, 0, 0]]
        missed_attack = [[1, 0, 0], [0, 0, 1]]
        counts = torch.tensor([good, good, missed_attack])
        self.assertAlmostEqual(tr.macro_transcription_f1(counts, [0, 0, 1]), 0.75)
        with self.assertRaises(ValueError):
            tr.macro_transcription_f1(counts, [0])

    def test_silence_excluded_from_spectral_convergence(self):
        import torch
        if __package__:
            from . import train_separator_onnx as sep
        else:
            import train_separator_onnx as sep
        pred = torch.full((1, 2, 1, 256), 0.1, requires_grad=True)
        target = torch.zeros_like(pred)
        def convergence():
            loss = sep.multi_res_stft_loss(pred, target, (64,))
            baseline = sep.multi_res_stft_loss(pred, target, (64,), sc_weight=0)
            return loss - baseline
        self.assertEqual(convergence().item(), 0)
        target[:, 0] = 0.2
        delta = convergence()
        self.assertAlmostEqual(delta.item(), 0.5, places=4)
        delta.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_events_to_targets_populates_off_center_contour_bins(self):
        if __package__:
            from . import train_transcriber_onnx as tr
        else:
            import train_transcriber_onnx as tr

        hop_sec = 0.01
        events = [
            # Plain 3-tuple stays centered.
            (0.0, 0.05, 60),
            # 4-tuple bends from -33.3 cents to +33.3 cents, then +1 semitone.
            (
                0.10,
                0.20,
                60,
                [(0.10, -1.0 / 3.0), (0.14, 0.0), (0.16, 1.0 / 3.0), (0.18, 1.0), (0.20, 1.0)],
            ),
        ]
        notes, onsets, contours = tr.events_to_targets(
            events, 0.0, 25, hop_sec, midi_offset=21, num_pitches=88, contour_bins=3
        )
        p = 60 - 21
        self.assertEqual(contours[2, p * 3 + 1], 1.0)  # centered 3-tuple
        self.assertEqual(contours[10, p * 3 + 0], 1.0)  # -33.3 cents
        self.assertEqual(contours[14, p * 3 + 1], 1.0)  # 0 cents
        self.assertEqual(contours[16, p * 3 + 2], 1.0)  # +33.3 cents
        self.assertEqual(contours[18, (p + 1) * 3 + 1], 1.0)  # +1 semitone shift
        self.assertEqual(notes[10, p], 1.0)
        self.assertEqual(onsets[10, p], 1.0)

    def test_separator_residual_mode_and_losses(self):
        import torch

        if __package__:
            from . import train_separator_onnx as sep
        else:
            import train_separator_onnx as sep

        torch.manual_seed(0)
        for mode in ("other", "uniform"):
            model = sep.DualBranchSeparator(
                num_stems=4, base_channels=8, residual_mode=mode, use_pos_encoding=True
            ).eval()
            time = torch.randn(1, 2, 4096)
            freq = sep.compute_external_stft(time)
            out = model(time, freq)
            self.assertEqual(out.shape, (1, 4, 2, 4096))
            self.assertTrue(torch.allclose(out.sum(dim=1), time, atol=1e-5))
            if mode == "other":
                expected = torch.tensor([0.0, 0.0, 1.0, 0.0]).reshape(1, 4, 1, 1)
                self.assertTrue(torch.equal(model.residual_weights, expected))

        # Verify silent-stem residual isolation: with zero mask/residual outputs,
        # only "other" (index 2) receives the residual mixture in "other" mode.
        t = torch.ones(1, 2, 256)
        est = torch.zeros(1, 4, 2, 256)
        err = t.unsqueeze(1) - est.sum(dim=1, keepdim=True)
        w_other = torch.tensor([0.0, 0.0, 1.0, 0.0]).reshape(1, 4, 1, 1)
        proj = est + err * w_other
        self.assertEqual(float(proj[:, 0].abs().max()), 0.0)
        self.assertEqual(float(proj[:, 1].abs().max()), 0.0)
        self.assertEqual(float(proj[:, 3].abs().max()), 0.0)
        self.assertTrue(torch.allclose(proj[:, 2], t))

        # Losses handle active and silent targets cleanly without NaN/Inf.
        tgt = torch.randn(2, 4, 2, 4096)
        tgt[:, 3] = 0.0  # silent vocals
        pred_clean = tgt.clone()
        pred_noisy = tgt + 0.1 * torch.randn_like(tgt)
        self.assertLess(
            float(sep.multi_res_stft_loss(pred_clean, tgt)),
            float(sep.multi_res_stft_loss(pred_noisy, tgt)),
        )
        self.assertLess(
            float(sep.si_sdr_loss(pred_clean * 0.5, tgt)),
            float(sep.si_sdr_loss(torch.randn_like(tgt), tgt)),
        )
        self.assertLess(
            float(sep.silent_stem_leakage_loss(pred_clean, tgt)),
            float(sep.silent_stem_leakage_loss(pred_noisy, tgt)),
        )
        self.assertTrue(torch.isfinite(sep.multi_res_stft_loss(pred_noisy, torch.zeros_like(tgt))))
        self.assertTrue(torch.isfinite(sep.si_sdr_loss(pred_noisy, torch.zeros_like(tgt))))

    def test_transcriber_multi_res_reverb_and_calibration(self):
        import torch

        if __package__:
            from . import train_transcriber_onnx as tr
        else:
            import train_transcriber_onnx as tr

        # Ensure vectorized FX functions have no .item() calls or batch Python loops.
        for fn in (tr._room_reverb_batch, tr._soft_knee_compress_batch, tr.apply_fx_augmentation):
            src = inspect.getsource(fn)
            self.assertNotIn(".item()", src)
            self.assertNotIn("range(x.shape[0])", src)

        low_c, low_bins = tr.build_low_res_split(
            22050, 2048, 8192, midi_offset=21, num_pitches=88, contour_bins=3, low_midi_cutoff=52.0
        )
        self.assertGreater(low_c, 0)
        self.assertLess(low_bins, 4097 // 4)
        model = tr.WideRangeTranscriber(multi_res_fft=True, low_n_fft=8192, low_midi_cutoff=52.0).eval()
        x = torch.randn(1, tr.BASIC_PITCH_WINDOW_SAMPLES, 1)
        n_l, o_l, c_l = model.forward_logits(x)
        expected_t = 1 + tr.BASIC_PITCH_WINDOW_SAMPLES // tr.DEFAULT_HOP_LENGTH
        self.assertEqual(n_l.shape, (1, expected_t, 88))
        self.assertEqual(o_l.shape, (1, expected_t, 88))
        self.assertEqual(c_l.shape, (1, expected_t, 88 * 3))

        # Vectorized reverb smoke test.
        fx = tr.apply_fx_augmentation(torch.randn(4, 2048, 1), 22050)
        self.assertEqual(fx.shape, (4, 2048, 1))
        self.assertTrue(torch.isfinite(fx).all())

        # Exact equivalence of histogram threshold sweep vs brute force.
        torch.manual_seed(7)
        note_logits = torch.randn(2, 50, 12)
        onset_logits = torch.randn(2, 50, 12)
        note_tgt = (torch.rand(2, 50, 12) > 0.7).float()
        onset_tgt = (torch.rand(2, 50, 12) > 0.85).float()
        grid = [0.2, 0.35, 0.5, 0.65, 0.8]
        cal = tr.calibrate_thresholds_from_logits(
            note_logits, onset_logits, note_tgt, onset_tgt, thresholds=grid
        )
        pn = torch.sigmoid(note_logits)
        po = torch.sigmoid(onset_logits)
        tn = note_tgt >= 0.5
        to = onset_tgt >= 0.5
        best_score = -1.0
        best_pair = None
        for nt in grid:
            pred_n = pn >= nt
            f_n = (2.0 * (pred_n & tn).sum().float()) / max(1.0, float((pred_n.sum() + tn.sum()).item()))
            for ot in grid:
                pred_g = (po >= ot) & pred_n
                f_g = (2.0 * (pred_g & to).sum().float()) / max(1.0, float((pred_g.sum() + to.sum()).item()))
                score = 0.5 * (float(f_n) + float(f_g))
                if score > best_score:
                    best_score = score
                    best_pair = (nt, ot)
        self.assertEqual((cal["note_thresh"], cal["onset_thresh"]), best_pair)
        self.assertAlmostEqual(cal["val_combined_f1"], best_score, places=5)

    def test_balanced_sampler_weights_and_warmup_scheduler(self):
        import torch

        if __package__:
            from . import train_transcriber_onnx as tr
        else:
            import train_transcriber_onnx as tr

        # Imbalanced dataset: root 0 has 2 crops, root 1 has 8 crops.
        root_ids = [0, 0] + [1] * 8
        weights = tr.compute_balanced_sample_weights(root_ids, [1.0, 1.0])
        self.assertAlmostEqual(sum(weights[:2]), 1.0, places=6)
        self.assertAlmostEqual(sum(weights[2:]), 1.0, places=6)
        # Custom ratio 3:1 -> root 0 total mass is 3x root 1 total mass.
        weights_3_1 = tr.compute_balanced_sample_weights(root_ids, [3.0, 1.0])
        self.assertAlmostEqual(sum(weights_3_1[:2]) / sum(weights_3_1[2:]), 3.0, places=6)
        with self.assertRaises(ValueError):
            tr.compute_balanced_sample_weights(root_ids, [0.0, 1.0])

        # Warmup scheduler: linear ramp to base lr, then cosine decay.
        param = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([param], lr=1e-2)
        sched = tr.build_lr_scheduler(opt, epochs=10, warmup_epochs=2)
        lrs = []
        for _ in range(10):
            lrs.append(opt.param_groups[0]["lr"])
            sched.step()
        self.assertAlmostEqual(lrs[0], 0.005, places=6)
        self.assertAlmostEqual(lrs[1], 0.010, places=6)
        self.assertAlmostEqual(lrs[2], 0.010, places=6)
        self.assertLess(lrs[-1], lrs[2])
        self.assertGreater(lrs[-1], 0.0)

    def test_init_weights_loading_dropout_compat_and_sisdr_amp_safety(self):
        import torch

        if __package__:
            from . import train_separator_onnx as sep
            from . import train_transcriber_onnx as tr
        else:
            import train_separator_onnx as sep
            import train_transcriber_onnx as tr

        with tempfile.TemporaryDirectory() as td:
            # Transcriber init-weights: raw state_dict and .last.pt dict + mismatch check.
            m_tr = tr.WideRangeTranscriber(multi_res_fft=True, low_n_fft=8192, low_midi_cutoff=52.0)
            raw_pt = Path(td) / "tr_raw.pt"
            last_pt = Path(td) / "tr.last.pt"
            torch.save(m_tr.state_dict(), raw_pt)
            torch.save(
                {
                    "model": m_tr.state_dict(),
                    "epoch": 9,
                    "midi_offset": 21,
                    "num_pitches": 88,
                    "contour_bins": 3,
                    "n_fft": 2048,
                    "multi_res_fft": True,
                    "low_n_fft": 8192,
                    "low_midi_cutoff": 52.0,
                },
                last_pt,
            )
            m_tr2 = tr.WideRangeTranscriber(multi_res_fft=True, low_n_fft=8192, low_midi_cutoff=52.0)
            tr.load_transcriber_checkpoint_weights(
                m_tr2,
                raw_pt,
                torch.device("cpu"),
                midi_offset=21,
                num_pitches=88,
                contour_bins=3,
                n_fft=2048,
                multi_res_fft=True,
                low_n_fft=8192,
                low_midi_cutoff=52.0,
            )
            tr.load_transcriber_checkpoint_weights(
                m_tr2,
                last_pt,
                torch.device("cpu"),
                midi_offset=21,
                num_pitches=88,
                contour_bins=3,
                n_fft=2048,
                multi_res_fft=True,
                low_n_fft=8192,
                low_midi_cutoff=52.0,
            )
            with self.assertRaises(SystemExit):
                tr.load_transcriber_checkpoint_weights(
                    m_tr2,
                    last_pt,
                    torch.device("cpu"),
                    midi_offset=21,
                    num_pitches=88,
                    contour_bins=3,
                    n_fft=2048,
                    multi_res_fft=False,
                    low_n_fft=8192,
                    low_midi_cutoff=52.0,
                )

            # Separator dropout=0.2 shares identical state_dict keys with dropout=0.0.
            m_sep0 = sep.DualBranchSeparator(num_stems=4, base_channels=8, dropout=0.0)
            m_sep_d = sep.DualBranchSeparator(num_stems=4, base_channels=8, dropout=0.2)
            self.assertEqual(set(m_sep0.state_dict().keys()), set(m_sep_d.state_dict().keys()))
            sep_pt = Path(td) / "sep.last.pt"
            torch.save(
                {
                    "model": m_sep0.state_dict(),
                    "epoch": 5,
                    "num_stems": 4,
                    "base_channels": 8,
                    "residual_mode": "other",
                    "use_pos_encoding": False,
                },
                sep_pt,
            )
            sep.load_separator_checkpoint_weights(
                m_sep_d,
                sep_pt,
                torch.device("cpu"),
                num_stems=4,
                base_channels=8,
                residual_mode="other",
                use_pos_encoding=False,
            )

        # SI-SDR loss and gradients stay finite on near-silent, zero, and extreme targets.
        pred = torch.randn(2, 4, 2, 1024, requires_grad=True)
        tgt = torch.randn(2, 4, 2, 1024)
        tgt[:, 0] = 0.0
        tgt[:, 1] = 1e-9  # near-silent target
        loss = sep.si_sdr_loss(pred, tgt)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())

        # All-silent batch with huge/nan prediction stays finite.
        pred_bad = torch.zeros(1, 4, 2, 512, requires_grad=True)
        with torch.no_grad():
            pred_bad.fill_(1e4)
        loss_sil = sep.si_sdr_loss(pred_bad, torch.zeros(1, 4, 2, 512))
        self.assertTrue(torch.isfinite(loss_sil))
        loss_sil.backward()
        self.assertTrue(torch.isfinite(pred_bad.grad).all())


if __name__ == "__main__":
    unittest.main()

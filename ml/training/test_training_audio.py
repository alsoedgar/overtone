"""Run offline with python -m unittest ml.training.test_training_audio."""

import importlib.util
import inspect
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Message

import numpy as np

if __package__:
    from .training_audio import (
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
    from training_audio import (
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


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TorchTrainerMathTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()

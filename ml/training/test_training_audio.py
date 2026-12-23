"""Run offline with python -m unittest ml.training.test_training_audio."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Message

import numpy as np

if __package__:
    from .training_audio import (
        crop_start, note_intervals, output_frames, read_crop, remix_batch, resolve_splits,
    )
else:
    from training_audio import (
        crop_start, note_intervals, output_frames, read_crop, remix_batch, resolve_splits,
    )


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


if __name__ == "__main__":
    unittest.main()

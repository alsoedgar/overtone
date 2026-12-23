"""Caption timing tests that don't require a model or audio dependencies."""

import io
from contextlib import redirect_stderr
from types import SimpleNamespace
import unittest

from ml.caption_audio import caption_lines, transcribe_audio


def word(text, start, end):
    return SimpleNamespace(word=text, start=start, end=end)


def lines(*words):
    return list(caption_lines([SimpleNamespace(words=words)]))


class CaptionTimingTest(unittest.TestCase):

    def test_breaks_keep_silences_out_of_cues(self):
        self.assertEqual(lines(
            word(" The", 0.1, 0.3),
            word(" song", 0.3, 0.8),
            word(" returns", 2.0, 2.6),
        ), [
            {"time_sec": 0.1, "end_sec": 0.8, "text": "The song"},
            {"time_sec": 2.0, "end_sec": 2.6, "text": "returns"},
        ])

    def test_punctuation_and_non_latin_text(self):
        cues = lines(word("안녕", 0, 0.4), word("!", 0.4, 0.5),
                     word(" 반가워", 0.6, 1.1))
        self.assertEqual([cue["text"] for cue in cues], ["안녕!", "반가워"])
        self.assertEqual(cues[0]["end_sec"], 0.5)

    def test_skips_missing_or_degenerate_timestamps(self):
        self.assertEqual(lines(word(" ", 1, 2), word("bad", 2, 2)), [])
        self.assertEqual(list(caption_lines([SimpleNamespace(words=None)])), [])

    def test_limits_cue_duration_and_length(self):
        cues = lines(word("A" * 55, 0, 0.5), word(" more", 0.6, 0.9),
                     word(" lyrics", 1, 5.7))
        self.assertEqual([cue["time_sec"] for cue in cues], [0, 0.6, 1])

    def test_transcribe_audio_primary_pass_disables_vad(self):
        calls = []

        class FakeModel:
            def transcribe(self, audio, **kwargs):
                calls.append((audio.read(), kwargs))
                return [SimpleNamespace(words=[word(" La", 0.1, 0.5)])], None

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            cues = transcribe_audio(FakeModel(), io.BytesIO(b"wav"), "en")

        self.assertEqual(len(calls), 1)
        payload, kwargs = calls[0]
        self.assertEqual(payload, b"wav")
        self.assertFalse(kwargs["vad_filter"])
        self.assertTrue(kwargs["word_timestamps"])
        self.assertEqual(kwargs["beam_size"], 5)
        self.assertFalse(kwargs["condition_on_previous_text"])
        self.assertEqual(kwargs["no_speech_threshold"], 0.9)
        self.assertEqual(kwargs["log_prob_threshold"], -1.5)
        self.assertEqual(cues, [{"time_sec": 0.1, "end_sec": 0.5, "text": "La"}])
        self.assertIn("pass=primary cues=1", err_buf.getvalue())

    def test_transcribe_audio_retries_permissively_when_empty(self):
        calls = []

        class FakeModel:
            def transcribe(self, audio, **kwargs):
                calls.append((audio.read(), kwargs))
                if len(calls) == 1:
                    return [], None
                return [SimpleNamespace(words=[word(" Oh", 1.0, 1.5)])], None

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            cues = transcribe_audio(FakeModel(), io.BytesIO(b"wav"), "en")

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], b"wav")
        self.assertEqual(calls[1][0], b"wav")
        self.assertFalse(calls[1][1]["vad_filter"])
        self.assertIsNone(calls[1][1]["no_speech_threshold"])
        self.assertIsNone(calls[1][1]["log_prob_threshold"])
        self.assertEqual(cues, [{"time_sec": 1.0, "end_sec": 1.5, "text": "Oh"}])
        self.assertIn("pass=fallback cues=1", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()

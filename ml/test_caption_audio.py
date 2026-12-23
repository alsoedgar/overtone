"""Caption timing tests that don't require a model or audio dependencies."""

from types import SimpleNamespace
import unittest

from ml.caption_audio import caption_lines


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


if __name__ == "__main__":
    unittest.main()

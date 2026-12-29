"""Caption timing tests that don't require a model or audio dependencies."""

import io
import os
from contextlib import redirect_stderr
from types import SimpleNamespace
import unittest
import wave
from unittest.mock import Mock, patch

from ml.caption_audio import caption_lines, cuda_ready, run_caption_model, silent_pcm, transcribe_audio


def word(text, start, end):
    return SimpleNamespace(word=text, start=start, end=end)


def lines(*words):
    return list(caption_lines([SimpleNamespace(words=words)]))


@patch.dict(os.environ, {"OVERTONE_ONNX_DEVICE": "auto"})
class CaptionDeviceTest(unittest.TestCase):
    def test_force_cpu_skips_driver(self):
        os.environ["OVERTONE_ONNX_DEVICE"] = "CpU"
        runtime = Mock()
        self.assertFalse(cuda_ready(runtime))
        runtime.get_cuda_device_count.assert_not_called()

    def test_missing_runtime_or_libraries(self):
        runtime = Mock()
        runtime.get_cuda_device_count.return_value = 0
        self.assertFalse(cuda_ready(runtime))
        runtime.get_cuda_device_count.return_value = 1
        runtime.get_supported_compute_types.return_value = {"float16"}
        self.assertFalse(cuda_ready(runtime, Mock(side_effect=OSError())))
        self.assertTrue(cuda_ready(runtime, Mock()))
        runtime.get_cuda_device_count.side_effect = RuntimeError()
        self.assertFalse(cuda_ready(runtime))

    def test_late_gpu_failure_rewinds_audio_and_discards_partial_cues(self):
        calls = []

        def decode(device):
            if device == "cuda":
                yield SimpleNamespace(words=[word("partial", 0, 0.2)])
                raise RuntimeError("GPU unavailable")
            yield SimpleNamespace(words=[word("complete", 0, 1)])

        def factory(name, *, device, compute_type, local_files_only):
            def transcribe(audio, **options):
                calls.append((device, compute_type, audio.read()))
                return decode(device), None

            self.assertTrue(local_files_only)
            return SimpleNamespace(model=SimpleNamespace(is_multilingual=False),
                                   transcribe=transcribe)

        with redirect_stderr(io.StringIO()):
            cues = run_caption_model(factory, "tiny.en", io.BytesIO(b"wav"), "en", True)
        self.assertEqual(calls, [("cuda", "float16", b"wav"), ("cpu", "int8", b"wav")])
        self.assertEqual([cue["text"] for cue in cues], ["complete"])

    def test_terminal_error_is_not_retried_forever(self):
        factory = Mock(side_effect=RuntimeError("invalid model"))
        with redirect_stderr(io.StringIO()), self.assertRaisesRegex(RuntimeError, "invalid model"):
            run_caption_model(factory, "bad", io.BytesIO(), "en", True)
        self.assertEqual(factory.call_count, 2)

    def test_explicit_cpu_skips_cuda_attempt(self):
        calls = []

        def factory(name, *, device, compute_type, local_files_only):
            calls.append((device, compute_type, local_files_only))
            return SimpleNamespace(
                model=SimpleNamespace(is_multilingual=False),
                transcribe=lambda audio, **opts: (
                    [SimpleNamespace(words=[word("ok", 0, 0.5)])],
                    None,
                ),
            )

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            cues = run_caption_model(factory, "tiny.en", io.BytesIO(b"wav"), "en", False)
        self.assertEqual(calls, [("cpu", "int8", True)])
        self.assertEqual([cue["text"] for cue in cues], ["ok"])
        self.assertIn("caption_device=cpu", err_buf.getvalue())

    def test_cuda_without_float16_returns_false(self):
        runtime = Mock()
        runtime.get_cuda_device_count.return_value = 1
        runtime.get_supported_compute_types.return_value = {"float32", "int8"}
        loader = Mock()
        self.assertFalse(cuda_ready(runtime, loader))
        loader.assert_not_called()

    def test_cuda_init_oom_falls_back_to_cpu_int8(self):
        calls = []

        def factory(name, *, device, compute_type, local_files_only):
            calls.append((device, compute_type))
            if device == "cuda":
                raise MemoryError("CUDA out of memory")
            return SimpleNamespace(
                model=SimpleNamespace(is_multilingual=False),
                transcribe=lambda audio, **opts: (
                    [SimpleNamespace(words=[word("recovered", 0, 0.8)])],
                    None,
                ),
            )

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            cues = run_caption_model(factory, "tiny.en", io.BytesIO(b"wav"), "en", True)
        self.assertEqual(calls, [("cuda", "float16"), ("cpu", "int8")])
        self.assertEqual([cue["text"] for cue in cues], ["recovered"])
        self.assertIn("Retrying on CPU", err_buf.getvalue())
        self.assertIn("caption_device=cpu", err_buf.getvalue())

    def test_partial_cuda_dll_failure_returns_false(self):
        runtime = Mock()
        runtime.get_cuda_device_count.return_value = 1
        runtime.get_supported_compute_types.return_value = {"float16"}
        loader = Mock(side_effect=[object(), OSError("missing cudnn")])
        self.assertFalse(cuda_ready(runtime, loader))
        self.assertEqual(loader.call_count, 2)

    def test_unset_env_still_probes_cuda(self):
        with patch.dict(os.environ, {}, clear=True):
            runtime = Mock()
            runtime.get_cuda_device_count.return_value = 1
            runtime.get_supported_compute_types.return_value = {"float16"}
            self.assertTrue(cuda_ready(runtime, Mock()))
            runtime.get_cuda_device_count.assert_called_once()

    def test_non_multilingual_model_exits_without_cpu_retry(self):
        factory = Mock(
            return_value=SimpleNamespace(
                model=SimpleNamespace(is_multilingual=False),
                transcribe=Mock(),
            )
        )
        with self.assertRaises(SystemExit) as ctx:
            run_caption_model(factory, "tiny.en", io.BytesIO(b"wav"), "es", True)
        self.assertEqual(ctx.exception.code, 2)
        self.assertEqual(factory.call_count, 1)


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
        self.assertEqual(lines(word("bad", None, 2), word("bad", 1, float("nan")),
                               word("bad", -1, 1)), [])
        self.assertEqual(lines(word(" ", 1, 2), word("bad", 2, 2)), [])
        self.assertEqual(list(caption_lines([SimpleNamespace(words=None)])), [])

    def test_nested_word_does_not_shorten_cue(self):
        self.assertEqual(lines(word("Long", 0, 1), word("!", 0.8, 0.9))[0]["end_sec"], 1)

    def test_digital_silence_preserves_quiet_audio_and_stream_position(self):
        for last_sample in (0, 1):
            stream = io.BytesIO()
            with wave.open(stream, "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                wav.writeframes(bytes(65536) + bytes([last_sample, 0]))
            stream.seek(3)
            self.assertEqual(silent_pcm(stream), last_sample == 0)
            self.assertEqual(stream.tell(), 3)
        self.assertFalse(silent_pcm(io.BytesIO(b"unknown")))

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

"""Read an Overtone WAV on stdin and emit a timed caption draft on stdout."""

import ctypes
import io
import json
import math
import os
import sys
import wave


def silent_pcm(audio):
    """Recognize all-zero signed PCM without rejecting quiet singing."""
    position = audio.tell()
    try:
        audio.seek(0)
        with wave.open(audio, "rb") as wav:
            if wav.getsampwidth() < 2 or not wav.getnframes():
                return False
            remaining = wav.getnframes()
            while remaining:
                count = min(remaining, 32768)
                block = wav.readframes(count)
                if (len(block) != count * wav.getnchannels() * wav.getsampwidth()
                        or block.count(0) != len(block)):
                    return False
                remaining -= count
            return True
    except (EOFError, wave.Error):
        return False
    finally:
        audio.seek(position)


def caption_lines(segments):
    """Break on pauses, punctuation and reading length, keeping word timing."""
    for segment in segments:
        # The permissive retry may otherwise invent words over an instrumental
        # passage. Require agreement between silence and decoding confidence.
        if (getattr(segment, "no_speech_prob", 0.0) >= 0.8
                and getattr(segment, "avg_logprob", 0.0) < -1.0):
            continue
        line = ""
        start = end = 0.0
        for word in segment.words or ():
            if (not word.word.strip() or word.start is None or word.end is None
                    or not math.isfinite(word.start) or not math.isfinite(word.end)
                    or word.start < 0 or word.end <= word.start):
                continue
            if line and (word.start - end >= 0.65 or word.end - start > 5
                         or len(line + word.word) > 58):
                yield {"time_sec": start, "end_sec": end, "text": line.strip()}
                line = ""
            if not line:
                start = word.start
                end = word.end
            line += word.word
            end = max(end, word.end)
            if line.rstrip().endswith((".", "?", "!", "。", "？", "！")):
                yield {"time_sec": start, "end_sec": end, "text": line.strip()}
                line = ""
        if line:
            yield {"time_sec": start, "end_sec": end, "text": line.strip()}


def transcribe_audio(model, audio, language):
    """Transcribe audio tuned for singing over music, with a permissive retry."""
    # Preserve quiet singing and repeated choruses. Avoid speech VAD and
    # n-gram bans. Limit high-temperature guesses and let the first detected
    # word follow a long instrumental intro within Whisper's 30-second window.
    options = dict(
        language=language,
        word_timestamps=True,
        beam_size=5,
        temperature=(0.0, 0.2, 0.4),
        max_initial_timestamp=29.0,
        hallucination_silence_threshold=2.0,
        condition_on_previous_text=False,
        vad_filter=False,
    )
    segments, _ = model.transcribe(
        audio,
        **options,
        no_speech_threshold=0.9,
        log_prob_threshold=-1.5,
    )
    cues = list(caption_lines(segments))
    if cues:
        print(f"pass=primary cues={len(cues)}", file=sys.stderr)
        return cues
    if hasattr(audio, "seek"):
        audio.seek(0)
    segments, _ = model.transcribe(
        audio,
        **options,
        no_speech_threshold=None,
        log_prob_threshold=None,
    )
    cues = list(caption_lines(segments))
    print(f"pass=fallback cues={len(cues)}", file=sys.stderr)
    return cues


def cuda_ready(runtime, load=ctypes.CDLL):
    """DirectML availability alone does not mean Whisper can run on CUDA."""
    if os.getenv("OVERTONE_ONNX_DEVICE", "").strip().lower() == "cpu":
        return False
    try:
        if runtime.get_cuda_device_count() < 1:
            return False
        if "float16" not in runtime.get_supported_compute_types("cuda"):
            return False
        # Some CTranslate2 builds abort instead of raising a Python error
        # when cuDNN or cuBLAS is missing at the first convolution.
        libraries = (("cublas64_12.dll", "cudnn64_9.dll") if os.name == "nt"
                     else ("libcublas.so.12", "libcudnn.so.9"))
        for library in libraries:
            load(library)
        return True
    except (OSError, RuntimeError, ValueError):
        return False


def run_caption_model(factory, model_name, audio, language, use_cuda):
    """Retry the entire recording, including failures in the lazy decoder."""
    for device in (("cuda", "cpu") if use_cuda else ("cpu",)):
        model = None
        try:
            audio.seek(0)
            model = factory(model_name, device=device,
                            compute_type="float16" if device == "cuda" else "int8",
                            local_files_only=True)
            if not model.model.is_multilingual and language != "en":
                sys.exit(2)
            cues = transcribe_audio(model, audio, language)
            print(f"caption_device={device}", file=sys.stderr)
            return cues
        except (RuntimeError, OSError, ValueError, MemoryError):
            model = None
            if device == "cpu":
                raise
            print("Caption GPU failed. Retrying on CPU.", file=sys.stderr)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import ctranslate2
    from faster_whisper import WhisperModel

    model_name, language = sys.argv[1:]
    audio = io.BytesIO(sys.stdin.buffer.read())
    if silent_pcm(audio):
        print("[]")
        return
    cues = run_caption_model(WhisperModel, model_name, audio, language,
                             cuda_ready(ctranslate2))
    print(json.dumps(cues, allow_nan=False))


if __name__ == "__main__":
    main()

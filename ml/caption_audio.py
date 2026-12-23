"""Read an Overtone WAV on stdin and emit a timed caption draft on stdout."""

import io
import json
import os
import sys


def caption_lines(segments):
    """Break on pauses, punctuation and reading length, keeping word timing."""
    for segment in segments:
        line = ""
        start = end = 0.0
        for word in segment.words or ():
            if not word.word.strip() or word.end <= word.start:
                continue
            if line and (word.start - end >= 0.65 or word.end - start > 5
                         or len(line + word.word) > 58):
                yield {"time_sec": start, "end_sec": end, "text": line.strip()}
                line = ""
            if not line:
                start = word.start
            line += word.word
            end = word.end
            if line.rstrip().endswith((".", "?", "!", "。", "？", "！")):
                yield {"time_sec": start, "end_sec": end, "text": line.strip()}
                line = ""
        if line:
            yield {"time_sec": start, "end_sec": end, "text": line.strip()}


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from faster_whisper import WhisperModel

    model_name, language = sys.argv[1:]
    audio = io.BytesIO(sys.stdin.buffer.read())
    model = WhisperModel(model_name, device="cpu", compute_type="int8",
                         local_files_only=True)
    if not model.model.is_multilingual and language != "en":
        sys.exit(2)
    segments, _ = model.transcribe(
        audio, language=language, word_timestamps=True, beam_size=3,
        condition_on_previous_text=False, vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 650},
    )
    print(json.dumps(list(caption_lines(segments)), allow_nan=False))


if __name__ == "__main__":
    main()

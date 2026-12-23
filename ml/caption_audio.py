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


def transcribe_audio(model, audio, language):
    """Transcribe audio tuned for singing over music, with a permissive retry."""
    segments, _ = model.transcribe(
        audio,
        language=language,
        word_timestamps=True,
        beam_size=5,
        condition_on_previous_text=False,
        vad_filter=False,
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
        language=language,
        word_timestamps=True,
        beam_size=5,
        condition_on_previous_text=False,
        vad_filter=False,
        no_speech_threshold=None,
        log_prob_threshold=None,
    )
    cues = list(caption_lines(segments))
    print(f"pass=fallback cues={len(cues)}", file=sys.stderr)
    return cues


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
    print(json.dumps(transcribe_audio(model, audio, language),
                     allow_nan=False))


if __name__ == "__main__":
    main()

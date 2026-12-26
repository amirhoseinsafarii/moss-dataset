import json


def build_annotations(recording_id, sample_rate, num_samples, segments):
    return {
        "recording_id": recording_id,
        "audio": f"audio/{recording_id}.wav",
        "sample_rate": sample_rate,
        "duration": round(num_samples / sample_rate, 4),
        "speakers": {
            sid: {
                "gender": next((s.get("gender", "unknown") for s in segments if s["speaker"] == sid), "unknown")
            }
            for sid in sorted({s["speaker"] for s in segments})
        },
        "segments": [
            {
                "start": float(s["start"]), "end": float(s["end"]),
                "speaker": str(s["speaker"]), "text": str(s.get("text", "")),
                "source": str(s.get("source", "")),
                "gender": str(s.get("gender", "unknown")),
                "style": str(s.get("style", "neutral"))
            } for s in segments
        ]
    }

def to_rttm(recording_id, segments):
    lines = []
    for s in segments:
        start = float(s["start"])
        duration = float(s["end"]) - start
        if duration <= 0:
            continue
        lines.append(
            f"SPEAKER {recording_id} 1 {start:.3f} {duration:.3f} "
            f"<NA> <NA> {s['speaker']} <NA> <NA>"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def to_moss_transcript(segments):
    """
    Convert annotation segments to MOSS format:
    [start_time][SPEAKER_ID]TEXT[end_time]
    """
    parts = []

    # مرتب‌سازی بر اساس زمان شروع
    ordered = sorted(
        segments,
        key=lambda s: float(s["start"])
    )

    for s in ordered:
        start = float(s["start"])
        end = float(s["end"])
        speaker = str(s["speaker"]).strip().upper()
        text = " ".join(str(s.get("text", "")).split())

        if not text:
            continue

        if start < 0 or end <= start:
            raise ValueError(
                f"Invalid segment: {start} - {end}"
            )

        parts.append(
            f"[{start:.2f}][{speaker}]{text}[{end:.2f}]"
        )

    return "".join(parts)

def to_moss_jsonl(recording_id, audio_path, segments):
    transcript = to_moss_transcript(segments)

    sample = {
        "conversation": [
            {
                "role": "user",
                "message_type": "text",
                "content": "Transcribe the audio with timestamps and speaker labels."
            },
            {
                "role": "user",
                "message_type": "audio",
                "content": audio_path
            },
            {
                "role": "assistant",
                "message_type": "text",
                "content": transcript
            }
        ]
    }

    return json.dumps(sample, ensure_ascii=False)
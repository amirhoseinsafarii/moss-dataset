import io
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd

def load_audio(data: bytes, target_sr: int = 16000, mono: bool = True):
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if mono:
        audio = audio.mean(axis=1, keepdims=True)
    if sr != target_sr:
        g = gcd(int(sr), int(target_sr))
        audio = resample_poly(audio, target_sr // g, sr // g, axis=0).astype("float32")
    return audio[:, 0] if mono else audio, target_sr

def normalize_audio(audio, peak=0.95):
    max_abs = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if max_abs > 0:
        audio = audio * (peak / max_abs)
    return np.clip(audio, -1.0, 1.0).astype("float32")

def mix_clips(clips, sr, normalize=True):
    if not clips:
        raise ValueError("No clips supplied")
    end_time = max(c["start"] + len(c["audio"]) / sr for c in clips)
    total = max(1, int(np.ceil(end_time * sr)))
    mix = np.zeros(total, dtype=np.float32)
    segments = []
    for c in clips:
        start = max(0, int(round(c["start"] * sr)))
        audio = np.asarray(c["audio"], dtype=np.float32).reshape(-1)
        stop = min(total, start + len(audio))
        if stop <= start:
            continue
        mix[start:stop] += audio[:stop-start]
        segments.append({
            "start": round(start / sr, 4),
            "end": round(stop / sr, 4),
            "speaker": c["speaker"], "text": c["text"],
            "source": c["source"], "gender": c["gender"], "style": c["style"]
        })
    if normalize:
        mix = normalize_audio(mix)
    else:
        mix = np.clip(mix, -1.0, 1.0)
    return mix, sorted(segments, key=lambda x: (x["start"], x["end"]))

def audio_to_wav_bytes(audio, sr):
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()

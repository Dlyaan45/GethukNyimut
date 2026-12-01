"""Generator sinyal audio WAV untuk notifikasi penggorengan dua tahap."""
import io
import wave
import numpy as np


def _encode_wav(data: np.ndarray, rate: int = 22050) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.astype(np.int16).tobytes())
    return buf.getvalue()


def beep_wav(freq: float = 880, dur: float = 0.22, repeats: int = 3, rate: int = 22050) -> bytes:
    t = np.linspace(0, dur, int(rate * dur), False)
    env = np.minimum(1.0, np.minimum(t / 0.015, (dur - t) / 0.02 + 1e-6))
    tone = (0.5 * env * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    gap = np.zeros(int(rate * 0.10), np.int16)
    return _encode_wav(np.concatenate([np.concatenate([tone, gap]) for _ in range(repeats)]), rate)


def frying_alert_wav(status: str = "ripe", rate: int = 22050) -> bytes:
    if status == "burnt":
        return beep_wav(freq=1320, dur=0.16, repeats=5, rate=rate)
    parts = []
    for freq in (1046.5, 1318.5, 1046.5, 1318.5):
        t = np.linspace(0, 0.16, int(rate * 0.16), False)
        env = np.minimum(1.0, np.minimum(t / 0.012, (0.16 - t) / 0.03 + 1e-6))
        parts.append((0.5 * env * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16))
        parts.append(np.zeros(int(rate * 0.07), np.int16))
    return _encode_wav(np.concatenate(parts), rate)

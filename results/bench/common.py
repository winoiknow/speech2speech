"""Shared input: a 16 kHz mono speech WAV (S2S_BENCH_WAV), e.g. silero-vad's tests/data/test.wav."""
import os, wave
import numpy as np
from scipy.signal import resample_poly

def speech() -> np.ndarray:
    with wave.open(os.environ["S2S_BENCH_WAV"]) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), "need 16 kHz mono int16"
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)

def to_24k(pcm: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(resample_poly(pcm.astype(np.float32), 3, 2)), -32768, 32767).astype(np.int16)

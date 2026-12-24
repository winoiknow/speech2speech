"""Does the new code produce the same results? Needs torch.hub's silero-vad for the old model."""
import numpy as np, torch
from scipy.signal import resample_poly
from common import speech, to_24k
from speech_to_speech.utils.resample import StreamResampler
from speech_to_speech.VAD.silero_onnx import SileroOnnxVAD

def old_resample(b, src, dst):  # the deleted api/openai_realtime/utils.py
    x = np.frombuffer(b, np.int16).astype(np.float32) / 32768.0
    g = np.gcd(dst, src)
    return np.clip(resample_poly(x, up=dst // g, down=src // g) * 32768, -32768, 32767).astype(np.int16).tobytes()

def snr(ref, got, delay=0):
    got = np.frombuffer(b"".join(got), np.int16).astype(float)[delay:]
    ref = ref[: got.size]; got = got[: ref.size]
    return 10 * np.log10((ref**2).sum() / ((ref - got) ** 2).sum())

pcm = speech(); mic = to_24k(pcm)
for name, x, src, dst, n, delay in (("in  24k→16k, 20 ms chunks", mic, 24000, 16000, 480, 10), ("out 16k→24k, 32 ms chunks", pcm, 16000, 24000, 512, 15)):
    g = np.gcd(src, dst); ref = resample_poly(x.astype(np.float64), dst // g, src // g)
    parts = [x[i : i + n].tobytes() for i in range(0, x.size, n)]
    r = StreamResampler(src, dst, fixed_ratio=True)
    print(f"{name}: SNR vs continuous resample: before {snr(ref, [old_resample(p, src, dst) for p in parts]):.1f} dB, after {snr(ref, [r.process(p) for p in parts], delay):.1f} dB")

old, _ = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True, skip_validation=True)
new = SileroOnnxVAD(); audio = pcm.astype(np.float32) / 32768
for rate, w, x in ((16000, 512, audio), (8000, 256, resample_poly(audio, 1, 2).astype(np.float32))):
    old.reset_states(); new.reset_states(); worst = 0.0; flips = 0; count = x.size // w
    with torch.no_grad():
        for i in range(count):
            f = x[i * w : (i + 1) * w].copy()
            a, b = old(torch.from_numpy(f), rate).item(), new(f, rate).item()
            worst = max(worst, abs(a - b)); flips += (a >= 0.6) != (b >= 0.6)
    print(f"silero {rate} Hz: {count} windows, max score difference {worst:.1e}, speech/silence decisions changed: {flips}")

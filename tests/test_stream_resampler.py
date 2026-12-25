"""StreamResampler / PCMStreamChunker: output must not depend on how audio is chunked."""

import numpy as np
import pytest
from scipy.signal import resample_poly

from speech_to_speech.TTS.pcm_stream import PCMStreamChunker
from speech_to_speech.utils.resample import StreamResampler

RATES = [(24000, 16000), (16000, 24000), (48000, 16000), (8000, 16000), (16000, 8000), (22050, 16000), (44100, 16000)]


def _signal(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return (6000 * np.sin(t * 0.05) + rng.normal(0, 1500, n)).astype(np.int16)


def _whole_clip(pcm: np.ndarray, src: int, dst: int) -> np.ndarray:
    g = np.gcd(src, dst)
    out = resample_poly(pcm.astype(np.float32), dst // g, src // g)
    return np.clip(np.rint(out), -32768, 32767).astype(np.int16)


def _random_splits(data: bytes, seed: int = 1, largest: int = 1500):
    rng = np.random.default_rng(seed)
    i = 0
    while i < len(data):
        n = int(rng.integers(1, largest))  # odd sizes split samples in half
        yield data[i : i + n]
        i += n


@pytest.mark.parametrize("src,dst", RATES)
@pytest.mark.parametrize("n", [1, 7, 480, 9001])
def test_streamed_output_matches_whole_clip(src, dst, n):
    pcm = _signal(n)
    r = StreamResampler(src, dst)
    out = b"".join(r.process(p) for p in _random_splits(pcm.tobytes())) + r.flush()
    got, want = np.frombuffer(out, np.int16), _whole_clip(pcm, src, dst)
    assert got.size == want.size
    assert np.abs(got.astype(int) - want).max() <= 1  # float32 rounding only


@pytest.mark.parametrize("src,dst,n_in,n_out", [(24000, 16000, 480, 320), (16000, 24000, 512, 768)])
def test_fixed_ratio_returns_full_share_every_call(src, dst, n_in, n_out):
    pcm = _signal(n_in * 20)
    r = StreamResampler(src, dst, fixed_ratio=True)
    parts = [r.process(pcm[i : i + n_in].tobytes()) for i in range(0, pcm.size, n_in)]
    assert [len(p) // 2 for p in parts] == [n_out] * 20
    # Same signal as the whole clip, delayed by the filter's half length.
    got = np.frombuffer(b"".join(parts), np.int16)
    want = _whole_clip(pcm, src, dst)
    delay = 10 if dst < src else 15
    assert np.abs(got[delay:].astype(int) - want[:-delay]).max() <= 1


def test_same_rate_is_passthrough_and_keeps_split_samples():
    r = StreamResampler(16000, 16000)
    assert r.process(b"\x01\x02\x03") == b"\x01\x02"
    assert r.process(b"\x04") == b"\x03\x04"


def test_history_stays_bounded():
    r = StreamResampler(24000, 16000, fixed_ratio=True)
    chunk = _signal(480).tobytes()
    for _ in range(500):
        r.process(chunk)
    assert r._buf.size < 480


def test_flush_starts_a_new_stream():
    pcm = _signal(3000).tobytes()
    r = StreamResampler(24000, 16000)
    first = r.process(pcm) + r.flush()
    assert r.process(pcm) + r.flush() == first


@pytest.mark.parametrize("src", [16000, 24000])
def test_chunker_pads_only_the_final_chunk(src):
    pcm = _signal(5000)
    c = PCMStreamChunker(src, 16000, 320)
    chunks = [x for p in _random_splits(pcm.tobytes()) for x in c.feed(p)] + list(c.finish())
    assert {x.size for x in chunks} == {320}
    want = _whole_clip(pcm, src, 16000) if src != 16000 else pcm
    got = np.concatenate(chunks)
    assert c.samples_out == want.size
    assert np.abs(got[: want.size].astype(int) - want).max() <= 1
    assert not got[want.size :].any()


def test_chunker_empty_stream_yields_nothing():
    c = PCMStreamChunker(24000, 16000, 320)
    assert list(c.feed(b"")) + list(c.finish()) == []

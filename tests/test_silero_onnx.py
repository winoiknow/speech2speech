"""The bundled ONNX Silero model: loads offline, validates input, isolates sessions."""

import copy

import numpy as np
import pytest

from speech_to_speech.VAD.silero_onnx import SileroOnnxVAD


@pytest.fixture(scope="module")
def template():
    return SileroOnnxVAD()


def _noise(n, seed=0):
    return np.random.default_rng(seed).normal(0, 0.3, n).astype(np.float32)


@pytest.mark.parametrize("rate,window", [(16000, 512), (8000, 256)])
def test_silence_scores_low(template, rate, window):
    vad = copy.deepcopy(template)
    probs = [vad(np.zeros(window, dtype=np.float32), rate).item() for _ in range(10)]
    assert all(0.0 <= p < 0.2 for p in probs)


def test_reset_makes_scores_repeatable(template):
    vad = copy.deepcopy(template)
    first = [vad(_noise(512, i), 16000).item() for i in range(5)]
    vad.reset_states()
    assert [vad(_noise(512, i), 16000).item() for i in range(5)] == first


def test_deepcopy_shares_weights_not_state(template):
    a, b = copy.deepcopy(template), copy.deepcopy(template)
    assert a._session is b._session
    b(_noise(512), 16000)
    before = b._state.copy()
    for i in range(10):
        a(_noise(512, i), 16000)
    a.reset_states()
    np.testing.assert_array_equal(b._state, before)


def test_bad_input_is_rejected(template):
    vad = copy.deepcopy(template)
    with pytest.raises(ValueError, match="512 samples"):
        vad(np.zeros(320, dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="24000"):
        vad(np.zeros(512, dtype=np.float32), 24000)

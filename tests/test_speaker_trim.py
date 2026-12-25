"""speaker-id: live turns must be trimmed exactly like enrollment samples."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

_PATH = Path(__file__).parents[1] / "speaker-id" / "app" / "quality.py"
_spec = importlib.util.spec_from_file_location("speaker_id_quality", _PATH)
quality = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = quality
_spec.loader.exec_module(quality)


def test_live_turn_is_trimmed_like_enrollment():
    speech = 0.1 * np.cos(np.arange(32000) / 5).astype(np.float32)
    padded = np.concatenate([np.zeros(8000, np.float32), speech, np.zeros(11200, np.float32)])
    assert np.array_equal(quality.trim_speech(padded), speech)
    assert np.array_equal(quality.trim_speech(padded), quality.check_sample(padded).audio)


def test_trim_keeps_audio_when_almost_nothing_is_left():
    silent = np.zeros(16000, np.float32)
    assert quality.trim_speech(silent) is silent

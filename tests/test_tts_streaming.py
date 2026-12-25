"""TTS audio must reach the pipeline while the endpoint is still sending."""

from queue import Queue
from threading import Event
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest

from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.messages import TTSInput
from speech_to_speech.TTS.elevenlabs_tts_handler import ElevenLabsTTSHandler, _ulaw_to_pcm16
from speech_to_speech.TTS.remote_openai_tts_handler import RemoteOpenAITTSHandler

TEXT = TTSInput(text="Hello there.", language_code="en")
PCM = (np.arange(3200) % 2000 + 1).astype(np.int16)  # 200 ms, never zero


def _handler(cls, **kwargs):
    return cls(Event(), queue_in=Queue(), queue_out=Queue(), setup_args=(Event(),), setup_kwargs=kwargs)


def _stream(body, headers=None):
    resp = MagicMock()
    resp.iter_bytes.return_value = body
    resp.headers = headers or {}
    resp.__enter__ = MagicMock(return_value=resp)
    resp.__exit__ = MagicMock(return_value=False)
    return resp


@pytest.fixture(params=[RemoteOpenAITTSHandler, ElevenLabsTTSHandler])
def handler_cls(request):
    return request.param


def test_first_chunk_arrives_before_the_stream_ends(handler_cls):
    reads = []

    def body():
        for i in range(5):
            reads.append(i)
            yield PCM.tobytes()

    h = _handler(handler_cls)
    with patch.object(h._client, "stream", return_value=_stream(body())):
        out = h.process(TEXT)
        next(out)
        assert reads == [0]
        rest = list(out)
    assert reads == [0, 1, 2, 3, 4]
    assert len(rest) == 49  # 5 x 200 ms in 20 ms chunks, minus the first


def test_odd_sized_reads_reassemble_exactly(handler_cls):
    data = PCM.tobytes()
    h = _handler(handler_cls)
    with patch.object(h._client, "stream", return_value=_stream(data[i : i + 333] for i in range(0, len(data), 333))):
        np.testing.assert_array_equal(np.concatenate(list(h.process(TEXT))), PCM)


def test_barge_in_stops_mid_clip(handler_cls):
    scope, reads = CancelScope(), []

    def body():
        for i in range(10):
            reads.append(i)
            if i == 2:
                scope.cancel()
            yield PCM.tobytes()

    h = _handler(handler_cls, cancel_scope=scope)
    with patch.object(h._client, "stream", return_value=_stream(body())):
        assert len(list(h.process(TEXT))) == 20  # two reads' worth
    assert reads == [0, 1, 2]


def test_dropped_connection_keeps_audio_already_received(handler_cls):
    def body():
        yield PCM.tobytes()
        raise httpx.ReadError("connection lost")

    h = _handler(handler_cls)
    with patch.object(h._client, "stream", return_value=_stream(body())):
        np.testing.assert_array_equal(np.concatenate(list(h.process(TEXT))), PCM)


def test_ulaw_decoding_matches_g711():
    pcm = np.frombuffer(_ulaw_to_pcm16(bytes([0x00, 0x7F, 0x80, 0xFF, 0x10, 0xD5])), np.int16)
    assert pcm.tolist() == [-32124, 0, 32124, 0, -15996, 716]


def test_elevenlabs_ulaw_is_decoded_and_resampled():
    ulaw = bytes(i % 256 for i in range(PCM.size))
    h = _handler(ElevenLabsTTSHandler, output_format="ulaw_8000")
    with patch.object(h._client, "stream", return_value=_stream([ulaw[:1001], ulaw[1001:]])):
        assert sum(c.size for c in h.process(TEXT)) == PCM.size * 2

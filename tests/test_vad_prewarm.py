"""VAD pre-warm: load Silero once at startup, deepcopy per session.

The factory loads Silero once and hands each session an independent ``deepcopy``,
keeping the load off the hot connect path. These tests pin:
  * the handler uses an injected model and never loads its own;
  * the factory's deepcopy/None plumbing;
  * the no-bleed property — concurrent copies keep independent VAD state — so
    multi-session can share the pre-warm without cross-talk.
"""

from queue import Queue
from threading import Event as ThreadingEvent

from speech_to_speech.pipeline.session_pipeline import HandlerFactory


class _StubModel:
    """Minimal stand-in for the Silero model: VADIterator only calls
    reset_states() at construction; the handler never calls it directly."""

    def __init__(self) -> None:
        self.reset_calls = 0

    def reset_states(self) -> None:
        self.reset_calls += 1


def test_handler_uses_injected_model_without_loading(monkeypatch):
    """An injected vad_model is used as-is; no model is loaded."""
    from speech_to_speech.VAD import vad_handler as vh

    def _boom(*a, **k):  # would fire only if the inject path fell through to load
        raise AssertionError("Silero must not load when vad_model is injected")

    monkeypatch.setattr(vh, "SileroOnnxVAD", _boom)

    stub = _StubModel()
    handler = vh.VADHandler(
        ThreadingEvent(),
        queue_in=Queue(),
        queue_out=Queue(),
        setup_args=(ThreadingEvent(),),  # should_listen
        setup_kwargs={"vad_model": stub},
    )
    assert handler.model is stub
    # VADIterator.__init__ resets the model exactly once on construction.
    assert stub.reset_calls == 1


def test_vad_uses_injected_turn_detector(monkeypatch):
    """When TURN_DETECTION=smart_turn and a shared detector is injected, the
    handler uses it as-is and never constructs/loads its own ONNX session."""
    from speech_to_speech.VAD import vad_handler as vh

    def _no_load(*a, **k):
        raise AssertionError("Silero must not load when a vad_model is injected")

    monkeypatch.setattr(vh, "SileroOnnxVAD", _no_load)

    class _Detector:
        available = True

    class _Model:
        def reset_states(self):
            pass

    shared = _Detector()
    handler = vh.VADHandler(
        ThreadingEvent(),
        queue_in=Queue(),
        queue_out=Queue(),
        setup_args=(ThreadingEvent(),),
        setup_kwargs={
            "vad_model": _Model(),
            "turn_detection": "smart_turn",
            "turn_detector": shared,
        },
    )
    assert handler.turn_detector is shared


def test_new_vad_model_none_without_template():
    f = HandlerFactory.__new__(HandlerFactory)  # bypass heavy __init__
    f._vad_template = None
    assert f._new_vad_model() is None


def test_new_vad_model_returns_independent_copy():
    f = HandlerFactory.__new__(HandlerFactory)
    f._vad_template = _StubModel()
    a = f._new_vad_model()
    b = f._new_vad_model()
    assert a is not f._vad_template
    assert b is not f._vad_template
    assert a is not b


def test_new_vad_model_failsafe_on_deepcopy_error():
    class _Uncopyable:
        def __deepcopy__(self, memo):
            raise RuntimeError("nope")

    f = HandlerFactory.__new__(HandlerFactory)
    f._vad_template = _Uncopyable()
    # Falls back to None (handler will load Silero itself) rather than raising.
    assert f._new_vad_model() is None


def test_prewarm_loads_the_bundled_model():
    from speech_to_speech.VAD.silero_onnx import SileroOnnxVAD

    f = HandlerFactory.__new__(HandlerFactory)
    f._vad_template = None
    f.prewarm_vad()
    a, b = f._new_vad_model(), f._new_vad_model()
    assert isinstance(a, SileroOnnxVAD)
    # Independence of the copies' state is covered in test_silero_onnx.py.
    assert a is not b

"""Tool arguments can hold keys and personal data, so they must never be logged."""

import logging
from queue import Queue
from types import SimpleNamespace

import pytest
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputItemDoneEvent

from speech_to_speech.api.openai_realtime.service import RealtimeService
from speech_to_speech.LLM.lm_output_processor import LMOutputProcessor
from speech_to_speech.pipeline.messages import LLMResponseChunk
from tests.test_responses_api_language_model import _make_handler, _make_request, _make_response, _make_stream

SECRET = "Bearer not-a-real-key"


def _tool_call():
    return ResponseFunctionToolCall(
        type="function_call", name="lookup", call_id="c1", arguments=f'{{"header": "{SECRET}"}}'
    )


@pytest.mark.parametrize("stream", [True, False])
def test_llm_to_client_path_logs_only_tool_names(caplog, stream):
    handler = _make_handler(stream=stream)
    if stream:
        event = ResponseOutputItemDoneEvent(
            type="response.output_item.done", item=_tool_call(), output_index=0, sequence_number=0
        )
        result = _make_stream([event])
    else:
        result = _make_response([_tool_call()])
    handler.client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: result))
    processor = object.__new__(LMOutputProcessor)
    processor.setup(text_output_queue=Queue())

    with caplog.at_level(logging.DEBUG):
        chunks = [c for c in handler.process(_make_request("Hi")) if isinstance(c, LLMResponseChunk)]
        for chunk in chunks:
            list(processor.process(chunk))

    assert any(SECRET in t.arguments for c in chunks for t in c.tools)  # still delivered
    assert "Tools: ['lookup']" in caplog.text
    assert SECRET not in caplog.text


def test_invalid_client_event_does_not_log_its_input(caplog):
    raw = {
        "type": "conversation.item.create",
        "item": {"type": "function_call_output", "call_id": 5, "output": {"key": SECRET}},
    }
    with caplog.at_level(logging.DEBUG):
        assert RealtimeService().parse_client_event(raw) is None
    assert "Invalid conversation.item.create payload" in caplog.text
    assert SECRET not in caplog.text

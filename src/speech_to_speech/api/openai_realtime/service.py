import logging
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Event as ThreadingEvent
from typing import Any, Callable, Literal, Optional, TypeVar, Union

from openai.types.realtime import (
    ConversationItemCreatedEvent,
    ConversationItemCreateEvent,
    ConversationItemInputAudioTranscriptionCompletedEvent,
    ConversationItemInputAudioTranscriptionDeltaEvent,
    InputAudioBufferAppendEvent,
    InputAudioBufferSpeechStartedEvent,
    InputAudioBufferSpeechStoppedEvent,
    RealtimeError,
    RealtimeErrorEvent,
    ResponseAudioDeltaEvent,
    ResponseAudioDoneEvent,
    ResponseAudioTranscriptDoneEvent,
    ResponseCancelEvent,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseCreatedEvent,
    ResponseCreateEvent,
    ResponseDoneEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    SessionCreatedEvent,
    SessionUpdatedEvent,
    SessionUpdateEvent,
)
from openai.types.realtime.realtime_response_create_params import RealtimeResponseCreateParams
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from speech_to_speech.api.openai_realtime.handlers import (
    AudioHandler,
    ConversationHandler,
    ResponseHandler,
    SessionHandler,
)
from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.LLM.chat import Chat, make_user_message
from speech_to_speech.pipeline.events import (
    AssistantTextEvent,
    PartialTranscriptionEvent,
    PipelineEvent,
    SpeechStartedEvent,
    SpeechStoppedEvent,
    TokenUsageEvent,
    TranscriptionCompletedEvent,
    TranscriptionCorrectedEvent,
)
from speech_to_speech.pipeline.messages import GenerateResponseRequest
from speech_to_speech.pipeline.queue_types import TextEventItem, TextPromptItem
from speech_to_speech.utils.resample import StreamResampler
from speech_to_speech.utils.utils import _generate_id

logger = logging.getLogger(__name__)

PIPELINE_SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512
BYTES_PER_SAMPLE = 2
CHUNK_SIZE_BYTES = CHUNK_SAMPLES * BYTES_PER_SAMPLE

_ResponseStatus = Literal["completed", "cancelled", "failed", "incomplete", "in_progress"]
_StatusReason = Literal["turn_detected", "client_cancelled", "max_output_tokens", "content_filter"]

_EVENT_TYPE_TO_MODEL: dict[str, type[BaseModel]] = {
    "input_audio_buffer.append": InputAudioBufferAppendEvent,
    "session.update": SessionUpdateEvent,
    "conversation.item.create": ConversationItemCreateEvent,
    "response.create": ResponseCreateEvent,
    "response.cancel": ResponseCancelEvent,
}

ClientEvent = Union[
    InputAudioBufferAppendEvent,
    SessionUpdateEvent,
    ConversationItemCreateEvent,
    ResponseCreateEvent,
    ResponseCancelEvent,
]

ServerEvent = Union[
    SessionCreatedEvent,
    SessionUpdatedEvent,
    RealtimeErrorEvent,
    InputAudioBufferSpeechStartedEvent,
    InputAudioBufferSpeechStoppedEvent,
    ConversationItemCreatedEvent,
    ConversationItemInputAudioTranscriptionDeltaEvent,
    ConversationItemInputAudioTranscriptionCompletedEvent,
    ResponseCreatedEvent,
    ResponseDoneEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseAudioDeltaEvent,
    ResponseAudioDoneEvent,
    ResponseAudioTranscriptDoneEvent,
    ResponseFunctionCallArgumentsDoneEvent,
]

RealtimeEvent = Union[ClientEvent, ServerEvent]


_UsageMetricsT = TypeVar("_UsageMetricsT", bound="UsageMetrics")


class UsageMetrics(BaseModel):
    """Per-response usage counters.

    Supports ``+=`` for rolling per-response metrics into a global total
    and ``reset()`` for clearing per-response state after rollup.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    audio_duration_s: float = 0.0
    responses_completed: int = 0
    responses_cancelled: int = 0
    tool_calls: int = 0
    turns: int = 0

    def __iadd__(self: _UsageMetricsT, other: "UsageMetrics") -> _UsageMetricsT:
        for field in UsageMetrics.model_fields:
            setattr(self, field, getattr(self, field) + getattr(other, field))
        return self

    def reset(self) -> None:
        for field, info in UsageMetrics.model_fields.items():
            setattr(self, field, info.default)


class GlobalUsageMetrics(UsageMetrics):
    """Server-wide metrics that extend per-response counters with
    connection and error tracking."""

    connections: int = 0
    # connection duration in seconds.
    # latency tts, llm, vad, stt (mean, max, p90)
    errors_by_type: dict[str, int] = Field(default_factory=dict)

    def record_error(self, error_type: str) -> None:
        self.errors_by_type[error_type] = self.errors_by_type.get(error_type, 0) + 1

    @property
    def total_errors(self) -> int:
        return sum(self.errors_by_type.values())


class ConnState(BaseModel):
    """Per-connection mutable state, including all protocol-level IDs."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    session_id: str = Field(default_factory=lambda: _generate_id("session"))
    conversation_id: str = Field(default_factory=lambda: _generate_id("conv"))
    runtime_config: RuntimeConfig = Field(default_factory=RuntimeConfig)
    # Observability (Phase D): wall-clock connect time and last-client-activity
    # time. last_activity_at is bumped on every inbound client event (touch) and
    # drives both /v1/sessions reporting and the optional idle reaper.
    connected_at: float = Field(default_factory=time.time)
    last_activity_at: float = Field(default_factory=time.time)
    in_response: bool = False
    audio_buffer_has_data: bool = False
    audio_remainder: bytes = b""
    # Streaming resamplers (client rate ↔ pipeline rate), created on first use.
    input_resampler: StreamResampler | None = None
    output_resampler: StreamResampler | None = None
    output_resampler_response_id: Optional[str] = None
    current_response_id: Optional[str] = None
    current_item_id: Optional[str] = None
    content_index: int = 0
    input_audio_duration_s: float = 0.0
    last_item_id: Optional[str] = None
    # Realtime output lifecycle: emit response.created / output_item.added /
    # content_part.added exactly once per response, tracked by these flags.
    response_created_sent: bool = False
    output_item_added: bool = False
    assistant_transcript: str = ""
    current_response_params: RealtimeResponseCreateParams | None = None
    response_usage: UsageMetrics = Field(default_factory=UsageMetrics)


class RealtimeService:
    """Translates between OpenAI Realtime protocol events and internal pipeline messages.

    One instance is shared across all WebSocket connections.  Per-connection
    state (response lifecycle, audio buffer) is tracked internally by
    connection id.
    """

    def __init__(
        self,
        text_prompt_queue: Queue[TextPromptItem] | None = None,
        should_listen: ThreadingEvent | None = None,
        chat_size: int = 10,
        text_output_queue: Queue[TextEventItem] | None = None,
        speaker_client: Any | None = None,
        diarize_enabled: bool = False,
    ) -> None:
        # Startup-time fallbacks. In realtime mode (Phase B) these stay None and
        # each connection's queues/events come from its bound SessionPipeline via
        # _pipelines; non-realtime/test callers still pass singletons here and the
        # per-conn accessors below fall back to them.
        self.text_prompt_queue = text_prompt_queue
        self.should_listen = should_listen
        self._chat_size = chat_size
        self._conns: dict[str, ConnState] = {}
        # conn_id → SessionPipeline (set by the router at connect, cleared at
        # disconnect). The per-connection unit of isolation; queues/events are
        # read from here in preference to the startup singletons.
        self._pipelines: dict[str, Any] = {}
        self.total_usage = GlobalUsageMetrics()
        # Serializes server-wide usage rollups. Connection register/unregister and
        # error recording all happen on the asyncio event-loop thread today, but
        # with N concurrent sessions this guards the cumulative counters against a
        # future off-loop writer (e.g. a metrics exporter) and gives /v1/usage a
        # consistent snapshot.
        self._usage_lock = threading.Lock()

        # Phase 4 (Tier 2): async diarization correction, OFF the hot path. The
        # corrected event is emitted onto the session's text_output queue from a
        # worker thread; the router drops it until a consumer handler is
        # registered (emit-and-drop).
        self.text_output_queue = text_output_queue
        self.speaker_client = speaker_client
        self.diarize_enabled = bool(diarize_enabled and speaker_client is not None)
        self._diarize_pool = ThreadPoolExecutor(max_workers=2) if self.diarize_enabled else None
        if self.diarize_enabled:
            logger.info("Diarization correction ENABLED (async, off hot path)")

        self.audio = AudioHandler(self)
        self.session = SessionHandler(self)
        self.response = ResponseHandler(self)
        self.conversation = ConversationHandler(self)

        self._pipeline_dispatch: dict[type[PipelineEvent], Callable[..., list[ServerEvent]]] = {
            SpeechStartedEvent: self.audio.on_speech_started,
            SpeechStoppedEvent: self.audio.on_speech_stopped,
            AssistantTextEvent: self.response.on_assistant_text,
            TokenUsageEvent: self._on_token_usage,
            PartialTranscriptionEvent: self.conversation.on_partial_transcription,
            TranscriptionCompletedEvent: self._on_transcription_completed,
        }

    # ── Connection lifecycle ─────────────────────

    def register(self) -> str:
        """Register a new connection and return its session_id."""
        state = ConnState(runtime_config=RuntimeConfig(chat=Chat(self._chat_size)))
        self._conns[state.session_id] = state
        with self._usage_lock:
            self.total_usage.connections += 1
        return state.session_id

    def unregister(self, conn_id: str) -> None:
        st = self._conns.pop(conn_id, None)
        if st is not None:
            # Suppress any in-flight compaction splice so a daemon worker can't
            # mutate a Chat tied to a closed session, and don't make further
            # billable LLM calls on its behalf once the splice is suppressed.
            st.runtime_config.chat.close()
            with self._usage_lock:
                self.total_usage += st.response_usage
            logger.info(
                "Session %s unregistered — cumulative: input_tokens=%d, output_tokens=%d, audio=%.2fs",
                conn_id,
                self.total_usage.input_tokens,
                self.total_usage.output_tokens,
                self.total_usage.audio_duration_s,
            )

    def _state(self, conn_id: str) -> ConnState:
        return self._conns[conn_id]

    @property
    def connection_ids(self) -> list[str]:
        return list(self._conns)

    def touch(self, conn_id: str) -> None:
        """Mark a session as active now (called on each inbound client event)."""
        st = self._conns.get(conn_id)
        if st is not None:
            st.last_activity_at = time.time()

    # ── Observability ────────────────────────────────

    def _session_state(self, conn_id: str) -> str:
        """Coarse session state for /v1/sessions: speaking | thinking | listening | idle."""
        st = self._conns.get(conn_id)
        if st is None:
            return "gone"
        pipeline = self._pipelines.get(conn_id)
        if pipeline is not None and pipeline.response_playing.is_set():
            return "speaking"
        if st.in_response:
            return "thinking"
        if st.audio_buffer_has_data:
            return "listening"
        return "idle"

    def get_sessions(self) -> list[dict[str, Any]]:
        """Snapshot of every live session for the /v1/sessions endpoint."""
        now = time.time()
        sessions: list[dict[str, Any]] = []
        for conn_id, st in list(self._conns.items()):
            sessions.append(
                {
                    "session_id": conn_id,
                    "conversation_id": st.conversation_id,
                    "state": self._session_state(conn_id),
                    "connected_at": st.connected_at,
                    "last_activity_at": st.last_activity_at,
                    "connected_s": round(now - st.connected_at, 1),
                    "idle_s": round(now - st.last_activity_at, 1),
                    "turns": st.response_usage.turns,
                    "in_response": st.in_response,
                    "usage": st.response_usage.model_dump(),
                }
            )
        return sessions

    def idle_session_ids(self, idle_timeout_s: float) -> list[str]:
        """Session ids whose last client activity is older than idle_timeout_s."""
        if idle_timeout_s <= 0:
            return []
        cutoff = time.time() - idle_timeout_s
        return [cid for cid, st in list(self._conns.items()) if st.last_activity_at < cutoff]

    # ── Per-connection pipeline binding ──────────────

    def attach_pipeline(self, conn_id: str, pipeline: Any) -> None:
        """Bind a connection's SessionPipeline so its queues/events drive this
        connection's transcription→LLM bridge and diarize emit."""
        self._pipelines[conn_id] = pipeline

    def detach_pipeline(self, conn_id: str) -> None:
        self._pipelines.pop(conn_id, None)

    def _text_prompt_queue(self, conn_id: str) -> Queue[TextPromptItem] | None:
        pipeline = self._pipelines.get(conn_id)
        return pipeline.text_prompt if pipeline is not None else self.text_prompt_queue

    def _text_output_queue(self, conn_id: str) -> Queue[TextEventItem] | None:
        pipeline = self._pipelines.get(conn_id)
        return pipeline.text_output if pipeline is not None else self.text_output_queue

    def _should_listen_for(self, conn_id: str) -> ThreadingEvent | None:
        pipeline = self._pipelines.get(conn_id)
        return pipeline.should_listen if pipeline is not None else self.should_listen

    # ── Client event parsing ─────────────────────

    @staticmethod
    def _next_event_id() -> str:
        return _generate_id("event")

    def parse_client_event(self, raw: Mapping[str, object]) -> Optional[ClientEvent]:
        raw_type = raw.get("type")
        event_type: Optional[str] = raw_type if isinstance(raw_type, str) else None
        if event_type is None:
            logger.warning("Client event missing 'type' field")
            return None
        model_cls = _EVENT_TYPE_TO_MODEL.get(event_type)
        if model_cls is None:
            logger.warning(f"Unknown client event type: {event_type}")
            return None
        try:
            return model_cls.model_validate(raw)  # type: ignore[return-value]
        except ValidationError as e:
            # Leave out the input: it can hold tool arguments or results.
            logger.error("Invalid %s payload: %s", event_type, e.errors(include_input=False, include_url=False))
            return None

    # ── Client event handlers ────────────────────

    def build_session_created(self, conn_id: str) -> SessionCreatedEvent:
        return self.session.build_session_created(conn_id)

    def handle_session_update(
        self, conn_id: str, event: SessionUpdateEvent
    ) -> RealtimeErrorEvent | SessionUpdatedEvent:
        return self.session.handle_session_update(conn_id, event)

    def handle_audio_append(self, conn_id: str, event: InputAudioBufferAppendEvent) -> list[bytes]:
        return self.audio.handle_audio_append(conn_id, event)

    def handle_audio_commit(self, conn_id: str) -> RealtimeErrorEvent | None:
        return self.audio.handle_audio_commit(conn_id)

    def encode_audio_chunk(self, conn_id: str, audio: bytes) -> list[ServerEvent]:
        return self.audio.encode_audio_chunk(conn_id, audio)

    def handle_response_create(self, conn_id: str, event: ResponseCreateEvent) -> ServerEvent | None:
        return self.response.handle_response_create(conn_id, event)

    def handle_response_cancel(self, conn_id: str) -> list[ServerEvent]:
        return self.response.handle_response_cancel(conn_id)

    def finish_audio_response(
        self,
        conn_id: str,
        status: _ResponseStatus = "completed",
        reason: _StatusReason | None = None,
    ) -> list[ServerEvent]:
        return self.response.finish_audio_response(conn_id, status, reason)

    def handle_conversation_item_create(self, conn_id: str, event: ConversationItemCreateEvent) -> list[ServerEvent]:
        return self.conversation.handle_conversation_item_create(conn_id, event)

    def dispatch_pipeline_event(self, conn_id: str, event: PipelineEvent) -> list[ServerEvent]:
        """Route a pipeline text_output_queue event to the appropriate handler."""
        handler = self._pipeline_dispatch.get(type(event))
        if handler is None:
            logger.debug("Unhandled pipeline event type: %s", type(event).__name__)
            return []
        return handler(conn_id, event)

    # ── STT → LM bridge ────────────────────────────

    def _on_transcription_completed(self, conn_id: str, event: TranscriptionCompletedEvent) -> list[ServerEvent]:
        """Handle a final STT transcription: emit protocol event, append to chat, trigger LM."""
        events = self.conversation.on_transcription_completed(conn_id, event)

        st = self._state(conn_id)
        cfg = st.runtime_config
        transcript = event.transcript
        if transcript:
            cfg.chat.add_item(make_user_message(transcript))

        # Captured BEFORE begin_turn_response starts the response's output item:
        # diarization must be keyed to the input item_id the client just received
        # in the completed event.
        input_item_id = self.response._current_item_id(conn_id)

        queue = self._text_prompt_queue(conn_id)
        if queue and transcript:
            queue.put(
                GenerateResponseRequest(
                    runtime_config=cfg,
                    language_code=event.language_code,
                )
            )
            # Open the response lifecycle now (response.created in_progress), not on
            # the first audio chunk, so the client gets a signal during the otherwise
            # silent STT→LLM→TTS gap.
            events.extend(self.response.begin_turn_response(conn_id))

        # Phase 4: kick off async diarization AFTER the LLM is already triggered, so
        # it never touches the turn's hot path. Submit-and-forget; the worker emits
        # a correction (or drops on any failure). The session's text_output queue is
        # captured now so the worker emits to the right connection.
        text_output = self._text_output_queue(conn_id)
        if self.diarize_enabled and event.audio_wav and self._diarize_pool is not None and text_output is not None:
            self._diarize_pool.submit(self._diarize_and_emit, input_item_id, event.audio_wav, text_output)

        return events

    def _diarize_and_emit(self, item_id: str, wav: bytes, text_output: Queue[TextEventItem]) -> None:
        """Worker: diarize off the hot path and emit a correction for ``item_id``.

        Runs in the diarize pool thread. Never raises (the client never raises and
        we guard the emit) so a failure can't take down the pool or the turn. The
        corrected event goes on the session's text_output queue; with no dispatch
        handler yet it's logged and dropped (emit-and-drop) — a consumer is a
        one-line follow-up.
        """
        try:
            assert self.speaker_client is not None  # only scheduled when diarize is enabled
            corr = self.speaker_client.diarize(wav, item_id=item_id, revision=1)
            logger.info(
                "diarize correction for %s: rev=%d, %d span(s) %s",
                item_id,
                corr.revision,
                len(corr.segments),
                [f"{s.label}:{s.decision}" for s in corr.segments],
            )
            if not corr.segments:
                return  # nothing to correct → don't emit a no-op
            event = TranscriptionCorrectedEvent(
                item_id=corr.item_id,
                revision=corr.revision,
                segments=[s.model_dump() for s in corr.segments],
            )
            text_output.put(event)
        except Exception as e:  # never let a background failure escape
            logger.debug("diarize correction for %s failed (%s) → dropped", item_id, e)

    # ── Metrics ────────────────────────────────────

    def _on_token_usage(self, conn_id: str, event: TokenUsageEvent) -> list[ServerEvent]:
        """Accumulate input/output token counts on the connection's usage metrics."""
        st = self._state(conn_id)
        st.response_usage.input_tokens += event.input_tokens
        st.response_usage.output_tokens += event.output_tokens
        logger.info(
            "Token usage (response): input=%d, output=%d",
            st.response_usage.input_tokens,
            st.response_usage.output_tokens,
        )
        return []

    def get_usage(self) -> dict[str, Any]:
        """Return cumulative usage metrics plus a live per-session breakdown.

        The cumulative totals only fold in a session's counters at unregister, so
        ``per_session`` surfaces the in-flight usage of sessions that are still
        connected (which the totals don't yet include)."""
        with self._usage_lock:
            data = self.total_usage.model_dump()
            data["total_errors"] = self.total_usage.total_errors
        data["total_tokens"] = data["input_tokens"] + data["output_tokens"]
        data["active_sessions"] = len(self._conns)
        data["per_session"] = {conn_id: st.response_usage.model_dump() for conn_id, st in list(self._conns.items())}
        return data

    # ── Error ───────────────────────────────────

    def make_error(self, message: str, _type: str) -> RealtimeErrorEvent:
        with self._usage_lock:
            self.total_usage.record_error(_type)
        return RealtimeErrorEvent(
            type="error",
            error=RealtimeError(message=message, type=_type),
            event_id=self._next_event_id(),
        )

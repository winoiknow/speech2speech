"""CPU per second of two-way 24 kHz audio through the project's own code, no network.

    PYTHONPATH=<src dir> hot_path.py [seconds]      (AEC is left out: this branch does not touch it)
"""
import base64, json, logging, sys, time
from collections import defaultdict
from queue import Queue
from threading import Event
import numpy as np
from common import speech, to_24k
from speech_to_speech.api.openai_realtime.service import RealtimeService
from speech_to_speech.VAD.vad_handler import VADHandler

logging.disable(logging.CRITICAL)
SECONDS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
pcm = np.resize(speech(), SECONDS * 16000)
mic = to_24k(pcm)
messages = [json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(mic[i : i + 480].tobytes()).decode()}) for i in range(0, mic.size, 480)]
service = RealtimeService(chat_size=10)
sid = service.register()
fmt = {"format": {"type": "audio/pcm", "rate": 24000}}
service.handle_session_update(sid, service.parse_client_event({"type": "session.update", "session": {"type": "realtime", "audio": {"input": fmt, "output": fmt}}}))
listen = Event(); listen.set()
vad = VADHandler(Event(), Queue(), Queue(), setup_args=(listen,), setup_kwargs={"text_output_queue": Queue()})
cfg = service._state(sid).runtime_config
cost, clock, utterances = defaultdict(float), time.process_time, []
for m in messages:
    t = clock(); event = service.parse_client_event(json.loads(m)); cost["in: json + pydantic"] += clock() - t
    t = clock(); chunks = service.handle_audio_append(sid, event); cost["in: base64 + resample"] += clock() - t
    t = clock()
    for c in chunks:
        utterances += [round(o.audio.size / 16000, 3) for o in vad.process((c, c, False, cfg))]
        listen.set()
    cost["in: VAD"] += clock() - t
raw = pcm.tobytes()
for i in range(0, len(raw), 1024):
    t = clock(); events = service.encode_audio_chunk(sid, raw[i : i + 1024]); cost["out: resample + base64"] += clock() - t
    t = clock(); [json.dumps(e.model_dump()) for e in events]; cost["out: serialise"] += clock() - t
print(f"total {sum(cost.values()) / SECONDS * 1000:.1f} ms CPU per s of audio; utterances (s): {utterances}")
for k, v in cost.items():
    print(f"  {k:24s} {v / SECONDS * 1000:6.2f}")

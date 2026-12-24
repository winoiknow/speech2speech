"""Instant STT + LLM, and a TTS that is instant or follows TTS_SCHEDULE ("3.1,5.9,8.7":
seconds at which each equal part of a TTS_SECONDS clip becomes available)."""
import asyncio, json, os, time
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from common import speech

app = FastAPI()
CLIP = speech()[: int(16000 * float(os.environ.get("TTS_SECONDS", "4")))].tobytes()
SCHEDULE = [float(x) for x in os.environ.get("TTS_SCHEDULE", "0").split(",")]
TEXT = "I am doing well today."

@app.post("/v1/audio/transcriptions")
async def stt(r: Request):
    await r.body()
    return {"text": "hello there", "language": "en"}

def response(status, output):
    return {"id": "resp_1", "object": "response", "created_at": 1, "model": "m", "status": status, "output": output,
            "parallel_tool_calls": False, "tool_choice": "auto", "tools": []}

@app.post("/v1/responses")
async def llm(r: Request):
    msg = {"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
           "content": [{"type": "output_text", "text": TEXT, "annotations": []}]}
    if not (await r.json()).get("stream"):
        return response("completed", [msg])
    events = [{"type": "response.created", "response": response("in_progress", [])},
              {"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": TEXT, "logprobs": []},
              {"type": "response.output_item.done", "output_index": 0, "item": msg},
              {"type": "response.completed", "response": response("completed", [msg])}]
    return StreamingResponse((f"event: {e['type']}\ndata: {json.dumps({**e, 'sequence_number': i})}\n\n" for i, e in enumerate(events)),
                             media_type="text/event-stream")

@app.post("/v1/audio/speech/stream")
async def tts(r: Request):
    await r.body()
    t0, part = time.monotonic(), len(CLIP) // len(SCHEDULE) // 2 * 2
    async def body():
        for k, at in enumerate(SCHEDULE):
            await asyncio.sleep(max(0, t0 + at - time.monotonic()))
            for i in range(k * part, (k + 1) * part, 8191):  # odd size: splits samples
                yield CLIP[i : min(i + 8191, (k + 1) * part)]
    return StreamingResponse(body(), media_type="application/octet-stream", headers={"X-Sample-Rate": "16000"})

uvicorn.run(app, host="127.0.0.1", port=int(os.environ["STUB_PORT"]), log_level="warning")

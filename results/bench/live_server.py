"""Run the real server on the stubs and drive real WebSocket clients (24 kHz, full duplex).

    live_server.py <src dir of the code under test> <port> <sessions> <turns> [--barge]
"""
import asyncio, base64, json, os, signal, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
import websockets
from common import speech, to_24k

SRC, PORT, N, TURNS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
BARGE = "--barge" in sys.argv
utterance = to_24k(speech()[: int(2.13 * 16000)]).tobytes()  # one utterance, no internal pause
SPEECH = [base64.b64encode(utterance[i : i + 960].ljust(960, b"\0")).decode() for i in range(0, len(utterance), 960)]
SILENCE = base64.b64encode(bytes(960)).decode()
FMT = {"format": {"type": "audio/pcm", "rate": 24000}}
stub_url = f"http://127.0.0.1:{PORT + 1}"
env = {**os.environ, "PYTHONPATH": SRC, "STUB_PORT": str(PORT + 1), "S2S_MAX_SESSIONS": str(N), "LLM_MODEL": "m"}
log = tempfile.NamedTemporaryFile("w", prefix="s2s_bench_", suffix=".txt", delete=False)
stub = subprocess.Popen([sys.executable, str(Path(__file__).with_name("stubs.py"))], env=env)
server = None

def get(url):
    return urllib.request.urlopen(url, timeout=1).read()

async def wait_up(url):
    for _ in range(160):
        try: return get(url)
        except urllib.error.HTTPError: return
        except OSError: await asyncio.sleep(0.25)
    raise SystemExit(f"{url} never came up; server log: {log.name}")

def cpu():
    f = open(f"/proc/{server.pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")

def rss():
    return next(int(l.split()[1]) // 1024 for l in open(f"/proc/{server.pid}/status") if l.startswith("VmRSS"))

async def client(k, r):
    async with websockets.connect(f"ws://127.0.0.1:{PORT}/v1/realtime", max_size=None) as ws:
        await ws.recv()
        await ws.send(json.dumps({"type": "session.update", "session": {"type": "realtime", "audio": {
            "input": {**FMT, "turn_detection": {"type": "server_vad", "silence_duration_ms": 500, "interrupt_response": True}}, "output": FMT}}}))
        queue, done = [], False
        async def mic():
            due = time.monotonic()
            while not done:
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": queue.pop(0) if queue else SILENCE}))
                due += 0.02
                await asyncio.sleep(max(0, due - time.monotonic()))
        task = asyncio.create_task(mic())
        await asyncio.sleep(k * 0.37 % 2)
        async def turn(cancel_after=None):
            queue.extend(SPEECH)
            stopped = first = last = None
            async with asyncio.timeout(45):
                while True:
                    e = json.loads(await ws.recv()); now = time.monotonic()
                    if e["type"] == "input_audio_buffer.speech_stopped": stopped = now
                    elif e["type"] == "response.output_audio.delta":
                        r["audio_s"] += len(base64.b64decode(e["delta"])) / 48000
                        if first is None: first = now; r["first"].append(now - stopped)
                        else: r["gap"].append(now - last)
                        last = now
                        if cancel_after is not None and now - first >= cancel_after:
                            await ws.send(json.dumps({"type": "response.cancel"})); return
                    elif e["type"] == "response.done": r["ok"] += 1; return
                    elif e["type"] == "error": r["errors"].append(e["error"]); return
        try:
            if BARGE:
                await turn(cancel_after=0.5)
                late, cancelled, t = 0, False, time.monotonic()
                while (left := t + 7 - time.monotonic()) > 0:  # outlive the rest of the TTS schedule
                    try: e = json.loads(await asyncio.wait_for(ws.recv(), left))
                    except TimeoutError: break
                    late += e["type"] == "response.output_audio.delta" and cancelled
                    cancelled |= e["type"] == "response.done"
                r["barge"] = f"cancelled={cancelled}, audio deltas after cancel={late}"
            for _ in range(TURNS):
                await turn(); await asyncio.sleep(0.3)
        except TimeoutError: r["errors"].append("timeout")
        done = True
        await task

def pct(v, q):
    return sorted(v)[min(len(v) - 1, int(len(v) * q))] * 1000

async def main():
    global server
    await wait_up(stub_url + "/docs")
    server = subprocess.Popen([sys.executable, "-m", "speech_to_speech.s2s_pipeline", "--mode", "realtime", "--host", "127.0.0.1", "--port", str(PORT),
        "--stt_openai_base_url", stub_url, "--tts_openai_base_url", stub_url, "--responses_api_base_url", stub_url + "/v1",
        "--responses_api_api_key", "x", "--responses_api_stream", "True"], env=env, stdout=log, stderr=log)
    await wait_up(f"http://127.0.0.1:{PORT}/v1/sessions")
    r = {"first": [], "gap": [], "ok": 0, "errors": [], "audio_s": 0.0}
    c0, t0 = cpu(), time.time()
    await asyncio.gather(*(client(k, r) for k in range(N)))
    load = (cpu() - c0) / (time.time() - t0) * 100
    print(f"sessions={N} turns ok={r['ok']}/{N * TURNS} errors={r['errors'][:2]} | server CPU {load:.1f}% of a core ({load / N:.1f}%/session) rss {rss()} MB"
          f" | first audio p50 {pct(r['first'], .5):.0f} p95 {pct(r['first'], .95):.0f} ms | delta gap p50 {pct(r['gap'], .5):.1f} p99 {pct(r['gap'], .99):.1f} max {max(r['gap']) * 1000:.0f} ms"
          f" | audio received {r['audio_s']:.2f} s" + (f" | barge-in: {r['barge']}" if BARGE else ""))

try:
    asyncio.run(main())
finally:
    for p in (server, stub):
        if p:
            p.send_signal(signal.SIGTERM)
            try: p.wait(8)
            except subprocess.TimeoutExpired: p.kill()

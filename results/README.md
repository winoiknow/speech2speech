# TTS streaming, ONNX Silero and streaming resampler: results

Branch `performance-gain`, compared with `main` at `4e5de4d`. Measured 2026-12-24.

| | Before | After |
|---|---|---|
| First audio, 3-sentence reply with F5-like timing | 8.8 s | **3.2 s** |
| CPU per second of two-way audio, one session | 38.0 ms | **15.3 ms** (−60%) |
| Server CPU, 16 active sessions | 103% of a core | **68%** (−34%) |
| Resampling quality, microphone in | 39.8 dB | **77.9 dB** |
| Resampling quality, speech out | 37.4 dB | **78.2 dB** |

## Why these changes

We first asked whether parts of the server should move to Rust. They shouldn't, for now.
[rust-anything](https://github.com/erkamyaman/rust-anything) `worth-it` found that the project's
own Python was 3% of a benchmark run, so porting it could speed that run up by at most 1.03x.
The real costs were waiting for complete TTS clips, running a small model through `torch`, and
redesigning a filter for every audio chunk. All three can be fixed in Python.

Echo cancellation was already in Rust and is unchanged.

## What changed

### 1. TTS audio plays as it arrives
The `openai-remote` (F5) and `elevenlabs` handlers used to wait for the whole clip. They now pass
audio on as it is received. MiniMax already did this.

- The gain depends on the endpoint sending audio in parts. F5 sends one part per sentence, so a
  **single-sentence reply gains little**. See `STREAM_BATCH_SENTENCES`.
- **Behaviour change:** if the connection drops mid-clip, the caller hears the part that arrived.
  Before, they heard nothing.
- If synthesis is slower than playback, there can now be a pause mid-reply.

Code: `TTS/pcm_stream.py` and the two handlers.

### 2. Silero VAD runs on ONNX Runtime
Same model, no longer loaded through `torch.hub`. The model file (Silero 6.2.1, MIT, 2.3 MB) ships
in the package, so the Docker build no longer needs `git` or a model download for it.

Over 1,875 windows at each of 8 and 16 kHz, scores differed by at most 0.000003 and no
speech/silence decision changed.

`torch` is still a dependency: it holds audio buffers, and `transformers` is still used. Memory use
is therefore about the same.

Code: `VAD/silero_onnx.py`.

### 3. Resampling is continuous
Each chunk used to be resampled as if it were a separate recording, which left a small error at
every chunk edge and redesigned the filter each time. `StreamResampler` designs the filter once and
carries history between chunks.

- It adds 0.6 ms of delay in each direction. Delta sizes are unchanged.
- The cleaner input can move speech boundaries slightly: one of three test utterances came out
  32 ms (one VAD window) longer.

Code: `utils/resample.py`, which replaces `api/openai_realtime/utils.py`.

## Detailed results

**CPU per second of two-way audio** (ms, mean of 3 runs, 24 kHz client, echo cancellation off)

| Stage | Before | After |
|---|---|---|
| Voice detection | 18.5 | 8.3 |
| Microphone in: base64 + resample | 11.0 | 3.3 |
| Speech out: resample + base64 | 7.3 | 2.4 |
| JSON and events | 1.3 | 1.2 |

**Live server, 16 sessions, 2 turns each**

| | Before | After |
|---|---|---|
| Turns completed | 32/32 | 32/32 |
| First audio, median / p95 | 32 / 271 ms | 28 / 76 ms |
| Gap between audio deltas, p99 / max | 31 / 67 ms | 25 / 34 ms |
| Memory | 775 MB | 730 MB |

**Interrupting a reply while TTS is still sending:** the response was cancelled, no audio followed,
and the next turn completed normally.

**Tests:** 468 pass, up from 416. Ruff and mypy are clean.

## Limits

- The STT, LLM and TTS services were local stubs. The F5-like stub sends 16.5 s of audio in three
  parts at 3.1, 5.9 and 8.7 s. The first and last times come from `docs/LATENCY.md`; the middle one
  is assumed. A later check of the F5 handler against a real F5
  server gave first audio at about 3 s of 9 s for three sentences. **ElevenLabs has not been tested.**
- The TTS timing is one turn per version. The live runs are short, on a shared 8-core machine, so
  trust the ratios more than the exact values.
- The Docker image builds with the edited `Dockerfile` and loads the VAD model offline.

## Run it again

You need a 16 kHz mono WAV of speech. These results used `tests/data/test.wav` from
[silero-vad](https://github.com/snakers4/silero-vad).

```bash
export S2S_BENCH_WAV=/path/to/test.wav

# CPU per stage. Point PYTHONPATH at another checkout's src/ to compare.
PYTHONPATH=src python results/bench/hot_path.py 60

# Same output as before? (downloads the old model through torch.hub)
PYTHONPATH=src python results/bench/parity.py

# Live server: <src> <port> <sessions> <turns>. Also uses port + 1. Linux only.
python results/bench/live_server.py src 18980 16 2

# First audio with F5-like timing. Add --barge to interrupt mid-reply.
TTS_SECONDS=16.5 TTS_SCHEDULE=3.1,5.9,8.7 python results/bench/live_server.py src 18970 1 1
```

Raw output is in [`raw/`](raw).

# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Stateful int16 PCM resampling for audio that arrives in pieces.

``scipy.signal.resample_poly`` treats every call as a complete signal: it designs
its FIR filter again each time and zero-pads both edges. On a live stream that
costs CPU per chunk and leaves an edge artifact at every chunk boundary.
:class:`StreamResampler` uses the same filter, designed once per rate pair, and
carries history across calls, so the output does not depend on the chunking.
"""

from __future__ import annotations

from functools import lru_cache
from math import gcd

import numpy as np
from scipy.signal import firwin, upfirdn

BYTES_PER_SAMPLE = 2


@lru_cache(maxsize=32)
def _design_filter(up: int, down: int) -> np.ndarray:
    """The default ``resample_poly`` low-pass (Kaiser 5.0, 10 taps per phase side)."""
    max_rate = max(up, down)
    taps = firwin(20 * max_rate + 1, 1.0 / max_rate, window=("kaiser", 5.0)) * up
    return taps.astype(np.float32)


class StreamResampler:
    """Resample one continuous int16 mono stream, fed as arbitrary byte chunks.

    ``fixed_ratio=False`` (default): samples are aligned with the input, exactly as
    ``resample_poly`` over the whole clip. Outputs that need audio not yet received
    are held back (under 1 ms), so call :meth:`flush` at the end of the clip.

    ``fixed_ratio=True``: each call returns its full share of samples at once (480 in
    at 24 kHz → 320 out at 16 kHz) by delaying the signal by the filter's half
    length (0.6 ms for 24↔16 kHz). Use this for open-ended streams; no flush needed.

    Not thread-safe: use one instance per stream.
    """

    def __init__(self, from_rate: int, to_rate: int, *, fixed_ratio: bool = False) -> None:
        if from_rate <= 0 or to_rate <= 0:
            raise ValueError(f"sample rates must be positive, got {from_rate} → {to_rate}")
        self.from_rate = from_rate
        self.to_rate = to_rate
        g = gcd(from_rate, to_rate)
        self._up = to_rate // g
        self._down = from_rate // g
        self._passthrough = self._up == self._down
        self._taps = np.zeros(0, dtype=np.float32)
        self._centre = 0  # filter centre, on the upsampled time axis
        self._skip = 0  # leading upfirdn outputs introduced by aligning the centre
        if not self._passthrough:
            taps = _design_filter(self._up, self._down)
            self._reach = len(taps) - 1
            self._centre = 0 if fixed_ratio else self._reach // 2
            pad = -self._centre % self._down
            self._taps = np.concatenate([np.zeros(pad, dtype=np.float32), taps]) if pad else taps
            self._skip = (self._centre + pad) // self._down
        self.reset()

    def reset(self) -> None:
        """Forget all history and start a new stream."""
        self._odd = b""  # half a sample left over from a split int16
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_start = 0  # input index of _buf[0]; always a multiple of _down
        self._received = 0  # input samples so far
        self._emitted = 0  # output samples so far

    def process(self, pcm: bytes) -> bytes:
        """Feed int16 LE bytes (any length) and return the output that is ready."""
        data = self._odd + pcm if self._odd else pcm
        usable = len(data) - len(data) % BYTES_PER_SAMPLE
        self._odd = data[usable:]
        if self._passthrough:
            return data[:usable]
        if not usable:
            return b""
        samples = np.frombuffer(data, dtype=np.int16, count=usable // BYTES_PER_SAMPLE).astype(np.float32)
        self._received += samples.size
        self._buf = np.concatenate([self._buf, samples])
        # Output m needs input up to floor((m*down + centre) / up).
        ready = -(-(self._received * self._up - self._centre) // self._down)
        return self._emit_until(ready)

    def flush(self) -> bytes:
        """Return the held-back tail (input padded with silence) and reset."""
        out = b""
        if not self._passthrough and self._received:
            tail = np.zeros(self._reach // self._up + 1, dtype=np.float32)
            self._buf = np.concatenate([self._buf, tail])
            out = self._emit_until(-(-self._received * self._up // self._down))
        self.reset()
        return out

    def _emit_until(self, end: int) -> bytes:
        if end <= self._emitted:
            return b""
        filtered = upfirdn(self._taps, self._buf, self._up, self._down)
        offset = self._skip - self._buf_start // self._down * self._up
        out = filtered[self._emitted + offset : end + offset]
        self._emitted = end
        # Drop input no future output can reach.
        oldest = max(0, (end * self._down + self._centre - self._reach) // self._up)
        new_start = oldest - oldest % self._down
        if new_start > self._buf_start:
            self._buf = self._buf[new_start - self._buf_start :]
            self._buf_start = new_start
        return np.clip(np.rint(out), -32768, 32767).astype(np.int16).tobytes()

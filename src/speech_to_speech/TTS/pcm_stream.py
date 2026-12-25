# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Turn a TTS byte stream into fixed-size pipeline chunks as it arrives."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from speech_to_speech.utils.resample import BYTES_PER_SAMPLE, StreamResampler


class PCMStreamChunker:
    """Resample int16 PCM to ``to_rate`` and cut it into ``chunk_samples`` arrays.

    Network reads split the audio anywhere, even inside a sample. Only the final
    chunk of a clip is zero-padded; padding mid-clip would be heard as clicks.
    """

    def __init__(self, from_rate: int, to_rate: int, chunk_samples: int) -> None:
        self._resampler = StreamResampler(from_rate, to_rate)
        self._chunk_bytes = chunk_samples * BYTES_PER_SAMPLE
        self._pending = b""
        self.samples_out = 0  # audio samples produced, excluding padding

    def feed(self, pcm: bytes) -> Iterator[np.ndarray]:
        self._add(self._resampler.process(pcm))
        usable = len(self._pending) - len(self._pending) % self._chunk_bytes
        ready, self._pending = self._pending[:usable], self._pending[usable:]
        for start in range(0, usable, self._chunk_bytes):
            yield np.frombuffer(ready[start : start + self._chunk_bytes], dtype=np.int16).copy()

    def finish(self) -> Iterator[np.ndarray]:
        self._add(self._resampler.flush())
        self._pending += b"\x00" * (-len(self._pending) % self._chunk_bytes)
        yield from self.feed(b"")

    def _add(self, pcm: bytes) -> None:
        self._pending += pcm
        self.samples_out += len(pcm) // BYTES_PER_SAMPLE

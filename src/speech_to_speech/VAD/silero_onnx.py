# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Silero VAD on ONNX Runtime.

Runs the ONNX export of the model that ``torch.hub`` used to load as TorchScript
(MIT, bundled in ``VAD/models``): same scores, about a third of the CPU, and no
download at build time or first start.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

MODEL_PATH = Path(__file__).parent / "models" / "silero_vad.onnx"

# sample rate → (window samples, context samples carried from the previous window)
_WINDOWS = {16000: (512, 64), 8000: (256, 32)}


class SileroOnnxVAD:
    """One session's streaming VAD state over a shared inference session.

    ``copy.deepcopy`` gives a fresh, independent state while sharing the weights;
    ONNX Runtime allows concurrent ``run`` calls on one session.
    """

    def __init__(self, session: Any = None) -> None:
        if session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            # A tiny model run every 32 ms: extra threads only add overhead.
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"])
        self._session = session
        self.reset_states()

    def __deepcopy__(self, memo: dict[int, Any]) -> SileroOnnxVAD:
        return SileroOnnxVAD(self._session)

    def reset_states(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context: np.ndarray | None = None
        self._rate = 0

    def __call__(self, x: Any, sampling_rate: int) -> np.float32:
        """Speech probability for one window (array or CPU tensor, float32 mono)."""
        if sampling_rate not in _WINDOWS:
            raise ValueError(f"Silero VAD supports {sorted(_WINDOWS)} Hz, got {sampling_rate}")
        window, context = _WINDOWS[sampling_rate]
        audio = np.asarray(x, dtype=np.float32).reshape(1, -1)
        if audio.shape[1] != window:
            raise ValueError(f"Silero VAD needs {window} samples at {sampling_rate} Hz, got {audio.shape[1]}")
        if self._rate != sampling_rate:
            self.reset_states()
            self._rate = sampling_rate
        if self._context is None:
            self._context = np.zeros((1, context), dtype=np.float32)
        audio = np.concatenate([self._context, audio], axis=1)
        prob, self._state = self._session.run(
            None, {"input": audio, "state": self._state, "sr": np.array(sampling_rate, dtype=np.int64)}
        )
        self._context = audio[:, -context:]
        return prob[0, 0]

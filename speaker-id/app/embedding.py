# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").

"""Speaker-embedding models behind a pluggable interface.

``Embedder`` is the contract the rest of the service codes against; swapping the
model is just a different implementation — nothing else changes. Voiceprints only
compare within one model, so changing it means enrolling everyone again.

  * RedimNetEmbedder — ReDimNet2-B6 (192-d), the default. Much better than ECAPA on
    short or noisy turns. Fast on a GPU, usable on a CPU.
  * EcapaEmbedder — SpeechBrain ECAPA-TDNN (spkrec-ecapa-voxceleb), 192-d,
    non-gated. The previous default; lighter on a CPU.
  * StubEmbedder — deterministic hash-based vector, no torch. Lets the service
    run for contract/CI tests without the model.

All embedders return an **L2-normalized** vector, so cosine similarity is a plain
dot product downstream.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger("speaker_id.embedding")


@runtime_checkable
class Embedder(Protocol):
    model_id: str
    dim: int
    device: str
    default_threshold: float  # cosine cutoff when SIMILARITY_THRESHOLD is not set

    def embed(self, audio_f32_16k: np.ndarray) -> np.ndarray: ...

    def warmup(self) -> None: ...


def _l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)


class StubEmbedder:
    """Deterministic, torch-free embedder for tests (same audio → same vector)."""

    device = "cpu"
    default_threshold = 0.65

    def __init__(self, dim: int = 192) -> None:
        self.model_id = "stub"
        self.dim = dim

    def embed(self, audio_f32_16k: np.ndarray) -> np.ndarray:
        h = hashlib.sha256(np.ascontiguousarray(audio_f32_16k, dtype=np.float32).tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
        return _l2(rng.standard_normal(self.dim).astype(np.float32))

    def warmup(self) -> None:
        return


class EcapaEmbedder:
    """SpeechBrain ECAPA-TDNN speaker encoder (lazy-loaded)."""

    default_threshold = 0.45

    def __init__(
        self,
        source: str = "speechbrain/spkrec-ecapa-voxceleb",
        savedir: str = "/models/ecapa",
        device: str = "cpu",
    ) -> None:
        self.model_id = source
        self.dim = 192
        self._source = source
        self._savedir = savedir
        self._device = self.device = device
        self._clf = None

    def _ensure(self) -> None:
        if self._clf is not None:
            return
        try:  # SpeechBrain ≥1.0
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:  # older layout
            from speechbrain.pretrained import EncoderClassifier
        logger.info("Loading ECAPA encoder %s → %s (%s)", self._source, self._savedir, self._device)
        self._clf = EncoderClassifier.from_hparams(
            source=self._source, savedir=self._savedir, run_opts={"device": self._device}
        )

    def embed(self, audio_f32_16k: np.ndarray) -> np.ndarray:
        import torch

        if audio_f32_16k.size == 0:
            raise ValueError("empty audio")
        self._ensure()
        wav = torch.from_numpy(np.ascontiguousarray(audio_f32_16k, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            emb = self._clf.encode_batch(wav).reshape(-1).cpu().numpy().astype(np.float32)
        return _l2(emb)

    def warmup(self) -> None:
        self._ensure()
        # one tiny forward pass so the first real call isn't cold
        try:
            self.embed(np.zeros(self._device and 16000 or 16000, dtype=np.float32) + 1e-4)
        except Exception as e:
            logger.warning("ECAPA warmup pass failed (non-fatal): %s", e)


REDIMNET_B6 = "redimnet2-b6-vb2+vox2+cnc2_v0-ptn"


class RedimNetEmbedder:
    """ReDimNet2 speaker encoder (github.com/PalabraAI/redimnet2, MIT).

    If the GPU is missing or fails, the SAME model continues on the CPU, so stored
    voiceprints stay valid. Clips are cut to their middle part: accuracy is flat
    beyond ~3 s of speech, and on a CPU a long clip would miss the caller's timeout.
    """

    default_threshold = 0.51
    max_seconds = {"cuda": 15.0, "cpu": 4.0}

    def __init__(self, model_id: str = REDIMNET_B6, savedir: str = "/models/redimnet2", device: str = "cpu") -> None:
        self.model_id = model_id
        self.dim = 192
        self.device = device
        self._path = f"{savedir}/{model_id.removeprefix('redimnet2-')}.pt"
        self._model = None

    def _load(self):
        import torch
        from redimnet2.redimnet2 import ReDimNet2Wrap

        ckpt = torch.load(self._path, map_location="cpu", weights_only=True)
        model = ReDimNet2Wrap(**ckpt["model_config"])
        model.load_state_dict(ckpt["state_dict"])
        return model.eval()

    def _forward(self, audio: np.ndarray) -> np.ndarray:
        import torch

        if self._model is None:
            logger.info("Loading %s (%s)", self.model_id, self.device)
            self._model = self._load().to(self.device)
        n = int(self.max_seconds[self.device.split(":")[0]] * 16000)
        start = max(0, (audio.size - n) // 2)
        wav = torch.from_numpy(np.ascontiguousarray(audio[start : start + n], dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            return self._model(wav.to(self.device)).reshape(-1).float().cpu().numpy()

    def embed(self, audio_f32_16k: np.ndarray) -> np.ndarray:
        if audio_f32_16k.size < 1600:
            raise ValueError("audio too short")
        try:
            emb = self._forward(audio_f32_16k)
        except RuntimeError as e:  # torch reports CUDA faults and out-of-memory this way
            if self.device == "cpu":
                raise
            logger.error("GPU failed (%s); using the CPU until restart", e)
            self.device, self._model = "cpu", None
            emb = self._forward(audio_f32_16k)
        if not np.isfinite(emb).all():
            raise ValueError("model returned invalid values")
        return _l2(emb)

    def warmup(self) -> None:
        # Errors propagate: a service without its model must not look healthy.
        rng = np.random.default_rng(0)
        for seconds in (1, 2, 3, 6):  # the first call at a new length is slow on a GPU
            self.embed((rng.standard_normal(seconds * 16000) * 0.05).astype(np.float32))


def resolve_device(device: str) -> str:
    """``auto`` → the GPU if there is one; a requested but missing GPU → CPU."""
    if device == "cpu":
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda" if device == "auto" else device
    if device != "auto":
        logger.warning("device %s is not available; using the CPU", device)
    return "cpu"


def make_embedder(model_id: str, savedir: str = "", device: str = "cpu") -> Embedder:
    if not model_id or model_id == "stub":
        return StubEmbedder()
    device = resolve_device(device)
    if model_id.startswith("redimnet2-"):
        return RedimNetEmbedder(model_id, savedir=savedir or "/models/redimnet2", device=device)
    return EcapaEmbedder(source=model_id, savedir=savedir or "/models/ecapa", device=device)

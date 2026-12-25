"""speaker-id: model choice, GPU fallback, clip length, saved audio and sample counts."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

APP = Path(__file__).parents[1] / "speaker-id" / "app"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"speaker_id_{name}", APP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


embedding, store, recordings = _load("embedding"), _load("store"), _load("recordings")


class FakeModel:
    """Stands in for ReDimNet2; `broken` devices raise like torch does."""

    def __init__(self, broken=()):
        self.broken, self.device, self.lengths = broken, None, []

    def to(self, device):
        self.device = device
        return self

    def __call__(self, wav):
        if self.device in self.broken:
            raise torch.OutOfMemoryError("CUDA out of memory")
        self.lengths.append(wav.shape[-1])
        return torch.ones(1, 192)


def _embedder(device, model, monkeypatch):
    e = embedding.RedimNetEmbedder(device=device)
    monkeypatch.setattr(e, "_load", lambda: model)
    # The fake never touches a real GPU, so keep tensors where they are.
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)
    return e


def test_gpu_failure_continues_on_cpu(monkeypatch):
    e = _embedder("cuda", FakeModel(broken=("cuda",)), monkeypatch)
    v = e.embed(np.ones(32000, np.float32))
    assert e.device == "cpu"
    assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-5)


def test_cpu_failure_is_reported(monkeypatch):
    with pytest.raises(RuntimeError):
        _embedder("cpu", FakeModel(broken=("cpu",)), monkeypatch).embed(np.ones(32000, np.float32))


@pytest.mark.parametrize("device,limit", [("cpu", 4), ("cuda", 15), ("cuda:0", 15)])
def test_long_clips_are_cut(device, limit, monkeypatch):
    model = FakeModel()
    e = _embedder(device, model, monkeypatch)
    e.embed(np.ones(60 * 16000, np.float32))
    e.embed(np.ones(2 * 16000, np.float32))
    assert model.lengths == [limit * 16000, 2 * 16000]


def test_too_short_audio_is_rejected(monkeypatch):
    with pytest.raises(ValueError):
        _embedder("cpu", FakeModel(), monkeypatch).embed(np.ones(100, np.float32))


@pytest.mark.parametrize(
    "asked,gpu,expected",
    [
        ("auto", True, "cuda"),
        ("auto", False, "cpu"),
        ("cuda", False, "cpu"),
        ("cuda:0", True, "cuda:0"),
        ("cpu", True, "cpu"),
    ],
)
def test_resolve_device(asked, gpu, expected, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)
    assert embedding.resolve_device(asked) == expected


def test_model_selection_and_cutoffs():
    assert embedding.make_embedder(embedding.REDIMNET_B6).default_threshold == 0.51
    ecapa = embedding.make_embedder("speechbrain/spkrec-ecapa-voxceleb")
    assert isinstance(ecapa, embedding.EcapaEmbedder) and ecapa.default_threshold == 0.45


def test_samples_from_another_model_are_not_counted(tmp_path):
    path = str(tmp_path / "s.db")
    old = store.SqliteNumpyStore(path, dim=192, embedding_model="old")
    sid = old.add_speaker("Ann", None)
    old.add_embedding(sid, np.ones(192, np.float32))
    new = store.SqliteNumpyStore(path, dim=192, embedding_model="new")
    assert old.list_speakers()[0].samples == 1
    assert new.list_speakers()[0].samples == 0
    assert new.query(np.ones(192, np.float32)) == []


def test_recordings_are_off_by_default_and_limited(tmp_path, monkeypatch):
    recordings.save("turn", "x", b"a")  # no folder set: does nothing
    folder = tmp_path / "rec"
    monkeypatch.setattr(recordings, "SAVE_AUDIO_DIR", str(folder))
    monkeypatch.setattr(recordings, "SAVE_AUDIO_MAX_FILES", 2)
    for i in range(3):
        recordings.save("turn", f"known-../Ann {i}", bytes([i]))
    files = sorted(folder.iterdir())
    assert [f.read_bytes() for f in files] == [b"\x01", b"\x02"]
    assert files[0].stat().st_mode & 0o777 == 0o600
    assert "Ann-1" in files[0].name

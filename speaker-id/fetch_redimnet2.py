"""Build step: download the pinned ReDimNet2 code (MIT) and its B6 weights."""

import hashlib
import io
import pathlib
import tarfile
import urllib.request

COMMIT = "c5bbe0b76e37df698c403f8844e41304ceab6307"
CODE = f"https://codeload.github.com/PalabraAI/redimnet2/tar.gz/{COMMIT}"
NAME = "b6-vb2+vox2+cnc2_v0-ptn.pt"
WEIGHTS = f"https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/{NAME}"
SHA256 = "295b968b39e846d8f4d4126bca51b1d409f765b90cc4478fdc5266ab5417a206"


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


weights = get(WEIGHTS)
if hashlib.sha256(weights).hexdigest() != SHA256:
    raise SystemExit(f"{NAME}: checksum mismatch")
models = pathlib.Path("/models/redimnet2")
models.mkdir(parents=True, exist_ok=True)
(models / NAME).write_bytes(weights)

with tarfile.open(fileobj=io.BytesIO(get(CODE))) as tar:
    root = f"redimnet2-{COMMIT}/"
    members = [m for m in tar if m.name.startswith(root + "redimnet2/") or m.name == root + "LICENSE"]
    for m in members:
        m.name = m.name.removeprefix(root)
    tar.extractall("/opt/redimnet2", members=members, filter="data")

# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").

"""Optional: keep the audio this service receives, for testing voice models.

Off unless SAVE_AUDIO_DIR is set. These are voice recordings of real people: get
their consent first, and turn it off and delete the folder when testing is done.
"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path

logger = logging.getLogger("speaker_id.recordings")

SAVE_AUDIO_DIR = os.environ.get("SAVE_AUDIO_DIR", "")
SAVE_AUDIO_MAX_FILES = int(os.environ.get("SAVE_AUDIO_MAX_FILES") or 500)


def save(kind: str, label: str, data: bytes) -> None:
    """Write one clip as received; the oldest go first once the limit is reached."""
    if not SAVE_AUDIO_DIR:
        return
    try:
        folder = Path(SAVE_AUDIO_DIR)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        label = re.sub(r"[^A-Za-z0-9.-]+", "-", label)[:60]
        path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**9:09d}_{kind}_{label}.wav"
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(data)
        for old in sorted(folder.glob("*.wav"))[:-SAVE_AUDIO_MAX_FILES]:
            old.unlink(missing_ok=True)
    except OSError as e:  # never let a full disk break recognition
        logger.warning("could not save audio (%s)", e)

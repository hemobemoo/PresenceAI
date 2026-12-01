"""In-memory audio clips for T1 training (ADR 0030 §1). Pure; tested on synthetic audio.

Run 20261130-r2 stopped here: `sf.write(buf, x, 16000, "FLAC")` passes "FLAC" as the subtype,
and a file object has no extension to take the format from.
"""

from __future__ import annotations

import io
from typing import Any

SR = 16000


def flac_bytes(x: Any, sr: int = SR) -> bytes:
    """16-bit FLAC of a mono float signal, as bytes (about half the size of 16-bit WAV)."""
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, x, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


END_SLACK_S = 0.5  # the PR-2 data run accepted a segment ending up to 0.5 s past the file


def cut(x: Any, start_s: float, end_s: float, sr: int = SR) -> Any:
    """The samples from start_s to end_s. An end up to END_SLACK_S past the file is cut at the
    file's end (as the data run checked, ADR 0027); an empty or other out-of-range segment is
    refused."""
    a, b = int(start_s * sr), int(end_s * sr)
    if len(x) < b <= len(x) + int(END_SLACK_S * sr):
        b = len(x)
    if not 0 <= a < b <= len(x):
        raise ValueError(f"segment {start_s}-{end_s} s is outside 0-{len(x) / sr:.2f} s")
    return x[a:b]

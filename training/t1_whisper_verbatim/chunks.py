"""Per-window chunks for long audio (ADR 0028 §12 as amended 2026-11-29; ADR 0029 §8). Pure.

Speech regions come from Silero VAD with the app's settings. Every chunk spans at most `max_s`
and every cut lies in a pause, except inside a speech region longer than `max_s`, which is cut
into equal parts. Speech is never dropped. A pause part that no neighbouring chunk can take
within `max_s` is decoded on its own (equal parts of at most `max_s`), unless it is shorter than
`min_s`: then it is not decoded and is returned in `skipped`, so it can be reported.

Amendment 2026-11-29: the first planner cut a long region every `max_s` and left the unclaimed
half of a pause as its own chunk, which made chunks as short as 8 ms; faster-whisper's word
alignment fails on a chunk under one log-mel frame (10 ms).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

EPS = 1e-9


class ChunkPlan(NamedTuple):
    chunks: list[tuple[float, float]]  # decoded, in order
    skipped: list[tuple[float, float]]  # pause parts shorter than min_s, not decoded


def equal_parts(a: float, b: float, max_s: float) -> list[tuple[float, float]]:
    """[a, b] in the fewest equal parts of at most max_s (no short remainder)."""
    if b - a <= EPS:
        return []
    k = max(1, math.ceil((b - a) / max_s - EPS))
    step = (b - a) / k
    return [(a + i * step, b if i == k - 1 else a + (i + 1) * step) for i in range(k)]


def _pieces(regions: Sequence[tuple[float, float]], duration: float, max_s: float):
    out = []
    for s, e in sorted(regions):
        s, e = max(0.0, s), min(duration, e)
        out += equal_parts(s, e, max_s)  # a region over max_s: equal parts, no sliver
    return out


def _groups(pieces, max_s: float) -> list[list[float]]:
    groups: list[list[float]] = []
    for s, e in pieces:
        if groups and e - groups[-1][0] <= max_s + EPS:
            groups[-1][1] = max(groups[-1][1], e)
        else:
            groups.append([s, e])
    return groups


def _extensions(groups, duration: float, max_s: float):
    """Left and right reach of each group into its pauses."""
    n = len(groups)
    gaps = [groups[i + 1][0] - groups[i][1] for i in range(n - 1)]
    head, tail = groups[0][0], duration - groups[-1][1]
    slack = [max(0.0, max_s - (e - s)) for s, e in groups]
    want_l = [head] + [g / 2 for g in gaps]
    want_r = [g / 2 for g in gaps] + [tail]
    left, right = [0.0] * n, [0.0] * n
    for i in range(n):  # up to the middle of each pause, slack shared between the two sides
        left[i] = min(want_l[i], max(slack[i] / 2, slack[i] - want_r[i]))
        right[i] = min(want_r[i], slack[i] - left[i])
    for i, g in enumerate(gaps):  # what one side cannot take of its half goes to the other side
        free_i = slack[i] - left[i] - right[i]
        free_j = slack[i + 1] - left[i + 1] - right[i + 1]
        short_i, short_j = g / 2 - right[i], g / 2 - left[i + 1]
        right[i] += min(short_j, free_i)
        left[i + 1] += min(short_i, free_j)
    return left, right


def plan_chunks(
    regions: Sequence[tuple[float, float]],
    duration: float,
    max_s: float = 30.0,
    min_s: float = 1.0,
) -> ChunkPlan:
    """Decoded chunks and skipped pause parts; together they cover 0 to `duration` in order."""
    chunks: list[tuple[float, float]] = []
    skipped: list[tuple[float, float]] = []
    if duration <= 0:
        return ChunkPlan(chunks, skipped)

    def pause(a: float, b: float) -> None:  # a pause part no neighbour took
        if b - a <= EPS:
            return
        if b - a < min_s:
            skipped.append((a, b))
        else:
            chunks.extend(equal_parts(a, b, max_s))

    groups = _groups(_pieces(regions, duration, max_s), max_s)
    if not groups:
        pause(0.0, duration)
        return ChunkPlan(chunks, skipped)
    left, right = _extensions(groups, duration, max_s)
    pos = 0.0
    for (gs, ge), lft, rgt in zip(groups, left, right, strict=True):
        s, e = max(pos, gs - lft), min(duration, ge + rgt)
        pause(pos, s)
        chunks.append((s, e))
        pos = e
    pause(pos, duration)
    return ChunkPlan(chunks, skipped)


def events_in(parts: Sequence[tuple[float, float]], events: Sequence[tuple[float, float]]) -> int:
    """How many events (start, end) overlap one of the parts at all (an upper bound on the
    events a skipped part can hide)."""
    return sum(any(s < b and e > a for a, b in parts) for s, e in events)

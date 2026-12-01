"""Blend two readings of the drawing (conceptual blending + reinterpretation).

The model for what the drawing most looks like draws most of the AI's ink; then,
mid-stroke, it hands the pen to the model for another plausible reading, which
has read the whole drawing (human strokes and the first model's part) and keeps
the same line going. With a fraction of 0.3 and readings cat/tiger: "mostly a
cat, finished as a tiger".
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import sketch_rnn
from .strokes import Point, path_length, trim_to_length

Lines = list[list[Point]]

# Duel options hand over this much of their ink (chosen at random per option);
# Greedy spreads its candidates evenly from 0 (no blend) up to the maximum.
DUEL_RANGE = (0.15, 0.4)
MAX_FRACTION = 0.4


def handoff(rows: list[Lines], base: Lines, alternates: list[str | None], fractions: list[float],
            budget: float, k: float, temperatures: list[float], width: float, height: float,
            nrng: np.random.Generator, load=sketch_rnn.load) -> list[Lines]:
    """For each row: keep the first (1 - fraction) of `budget` px of its lines, then let
    the alternate subject's model continue the last kept stroke with the rest of the ink.

    rows: each row's AI lines in canvas px, in drawing order. base: the drawing so far
    (canvas px), which the alternate model reads first. k: canvas px per model unit
    (the same scale the first model drew at). Rows with no alternate or fraction 0
    are only trimmed to the budget. `load(subject)` gives the alternate's model:
    decoder-only by default, or a VAE guided by the drawing (latent.reader).
    """
    out = [trim_to_length(lines, budget) for lines in rows]
    groups: dict[str, list[int]] = defaultdict(list)
    for i, (alt, f) in enumerate(zip(alternates, fractions)):
        if alt and f > 0:
            kept = trim_to_length(rows[i], budget * (1 - f))
            if kept:
                out[i] = kept
                groups[alt].append(i)

    for alt, idx in groups.items():
        model = load(alt)
        drawings = [base + out[i] for i in idx]
        origin = [d[0][0] for d in drawings]
        cursors = model.prime_batch([[[(x / k, y / k) for x, y in line] for line in d] for d in drawings],
                                    hold_last=True)
        remaining = [max(0.0, budget - sum(path_length(s) for s in out[i])) / k for i in idx]
        sketches = model.generate_batch(cursors, [temperatures[i] for i in idx], nrng, stop_length=remaining)
        for i, o, sk in zip(idx, origin, sketches):
            more = [[(min(max(o[0] + x * k, 0.0), width), min(max(o[1] + y * k, 0.0), height)) for x, y in s]
                    for s in sk.strokes]
            if more and out[i]:
                # The alternate's first stroke starts where the kept stroke stopped: join them.
                out[i][-1] = out[i][-1] + more[0][1:]
                more = more[1:]
            out[i] = trim_to_length(out[i] + more, budget)
    return out

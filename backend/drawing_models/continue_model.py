"""CONTINUE: the AI extends the human's strokes, then finishes the drawing from there.

1. Extend: for every human stroke, SketchRNN (trained on Quick Draw doodles of
   the subject) first reads the entire drawing: the other human strokes, any
   extensions it has already made, and finally that stroke. The pen is held
   down at the stroke's end, so the model's next move continues that line,
   and its shape depends on everything already on the page.
2. Finish: with the human's strokes and its extensions in memory, the model
   keeps drawing until the subject is complete, so the result reads as a
   whole object built out of the human's lines.

Unlike Complete, which only adds separate new strokes, Continue's first marks
grow out of the ends of the human's lines. Only open lines are extended (a closed
shape like a head outline has no end to continue), and the extensions get at most
EXTEND_SHARE of the ink, so most of it goes to building the subject.
"""

from __future__ import annotations

import math

import numpy as np

from . import latent, sketch_rnn
from .canvas import DrawingContext
from .complete_model import finish, start_in_open_space
from .strokes import Point, Stroke, dist, path_length, simplify

CANDIDATES = 5          # alternative extensions sampled per stroke
MAX_STEPS = 60          # model steps per extension
MAX_EXTENDED = 3        # only extend the most recent open strokes
MIN_LENGTH = 12.0       # px; shorter extensions are invisible next to the stroke
# The model tends to lift the pen early; make each extension at least this
# fraction of its share of the ink.
FORCED_FRACTION = 0.6
# Extensions share at most this fraction of the ink (the rest finishes the subject).
EXTEND_SHARE = 0.3
DEFAULT_INK = 300.0     # px, when the context has no ink budget
# A stroke whose ends are closer than this fraction of its length (or 20 px) is closed.
CLOSED_GAP = 0.15


def is_open(points: list[Point]) -> bool:
    """True if the stroke has two free ends to continue (not a closed shape or a dot)."""
    length = path_length(points)
    return length >= MIN_LENGTH and dist(points[0], points[-1]) > max(20.0, CLOSED_GAP * length)


def _extend(model: sketch_rnn.SketchRNN, lines: list[list[Point]], k: float, ctx: DrawingContext,
            target_length: float, nrng: np.random.Generator) -> list[Point] | None:
    """Continue the LAST of `lines` (canvas px) by about `target_length` px, with the
    model having read all of them."""
    origin = lines[0][0]
    cursor = model.prime([[(x / k, y / k) for x, y in line] for line in lines], hold_last=True)
    target = max(target_length, 30.0)
    for temperature in (ctx.temperature, ctx.temperature + 0.2):
        best = None
        sketches = model.generate_batch(cursor, [temperature] * CANDIDATES, nrng, max_steps=MAX_STEPS,
                                        stop_at_lift=True, min_length=FORCED_FRACTION * target / k,
                                        stop_length=target / k)
        for sk in sketches:
            if not sk.strokes:
                continue
            line = [(origin[0] + x * k, origin[1] + y * k) for x, y in sk.strokes[0]]
            length = path_length(line)
            if length < MIN_LENGTH:
                continue
            off_canvas = sum(not ctx.in_bounds(p) for p in line) / len(line)
            # Prefer on-canvas extensions about as long as the stroke they continue.
            score = off_canvas * 3 + abs(math.log(length / target)) * 0.5 + (0 if sk.finished else 0.3)
            if best is None or score < best[0]:
                best = (score, line)
        if best is not None:
            return [(min(max(x, 0.0), ctx.width), min(max(y, 0.0), ctx.height)) for x, y in best[1]]
    return None


def generate(ctx: DrawingContext) -> tuple[list[Stroke], str]:
    nrng = np.random.default_rng(ctx.rng.getrandbits(63))
    model, k = latent.drawing_model(ctx, nrng)
    name = ctx.subject.replace("_", " ")
    style = ctx.ai_style()

    if not ctx.strokes:
        placed = start_in_open_space(model, ctx, nrng)
        if not placed:
            return [], ""
        return [Stroke(points=p, **style) for p in placed], f"Nothing to continue yet, so I started a {name}."

    human = [simplify(s.points, 1.5) for s in ctx.strokes]

    # 1. Extend the most recent open strokes, each with the whole drawing in the
    #    model's memory, sharing EXTEND_SHARE of the ink.
    extensions: list[list[Point]] = []
    to_extend = [i for i, h in enumerate(human) if is_open(h)][-MAX_EXTENDED:]
    share = EXTEND_SHARE * (ctx.ink_budget or DEFAULT_INK) / max(1, len(to_extend))
    for i in to_extend:
        others = [h for j, h in enumerate(human) if j != i] + extensions
        line = _extend(model, others + [human[i]], k, ctx, min(share, ctx.strokes[i].length), nrng)
        if line:
            extensions.append(line)

    # 2. Finish the drawing with the human's strokes and the extensions as its start.
    rest = finish(model, human + extensions, k, ctx, nrng) or []

    if not extensions and not rest:
        return [], ""
    parts = []
    if extensions:
        n, total = len(extensions), len(to_extend)
        if total == 1:
            parts.append("extended your stroke")
        elif n == total:
            parts.append(f"extended each of your {total} strokes")
        else:
            parts.append(f"extended {n} of your {total} open strokes")
    if rest:
        parts.append(f"added {len(rest)} more to make a {name}")
    else:
        parts.append(f"steering toward a {name}")
    msg = "I " + " and ".join(parts) + "."
    return [Stroke(points=p, **style) for p in extensions + rest], msg

"""Generate the AI's turn from the canvas.

Subjects come from recognizing the drawing (drawing_models/recognizer.py): the
AI draws what the drawing most looks like, and varies it by handing part of its
ink to the model for another plausible reading (drawing_models/blend.py). On a
blank canvas, or with recognition off, subjects are random and not blended.

- Complete / Continue (the dueling_artists design): two limited-ink alternatives
  with distinct subjects; the human chooses one to keep.
- Greedy: the AI tries many alternatives limited to the ink the human drew this
  turn and returns the one AuDrA rates most creative, so there's nothing to choose.

`score_options` adds AuDrA scores for the console report.
"""

from __future__ import annotations

import logging
import os
import random
import time
from typing import Any

from PIL import Image

import numpy as np

from drawing_models import (DEFAULT_MODE, MODELS, SUBJECTS, DrawingContext, Stroke, recognizer,
                            render, stroke_to_action, strokes_from_actions)
from drawing_models import blend, latent
from drawing_models.canvas import Scorer
from drawing_models.strokes import dist, ink_length, simplify

log = logging.getLogger(__name__)


INK_LIMIT = 300.0
MAX_SUBJECT_ATTEMPTS = 6
# Greedy: how many candidates it tries, and how many random subjects it spreads them across.
DEFAULT_ITERATIONS = 10
GREEDY_SUBJECTS = 3
# Alternate readings of the drawing available for blending (recognition only).
ALTERNATES = 3
MIN_INK = 3.0  # px; below this the human effectively drew nothing
# The models re-read the drawing every turn; keep only the most recent strokes so
# long sessions (rounds are unlimited) stay fast.
MAX_CONTEXT_STROKES = 40


def trim_strokes(strokes: list[Stroke], limit: float = INK_LIMIT) -> list[Stroke]:
    """Keep strokes in order, interpolating the final point at the budget edge."""
    kept = []
    remaining = limit
    for stroke in strokes:
        if remaining <= 0:
            break
        if not stroke.points:
            continue
        points = [stroke.points[0]]
        for point in stroke.points[1:]:
            length = dist(points[-1], point)
            if length > remaining:
                fraction = remaining / length
                last = points[-1]
                points.append((last[0] + (point[0] - last[0]) * fraction,
                               last[1] + (point[1] - last[1]) * fraction))
                remaining = 0
                break
            points.append(point)
            remaining -= length
        if len(points) > 1:
            kept.append(Stroke(points=points, color=stroke.color, size=stroke.size,
                               opacity=stroke.opacity, closed=False, kind=stroke.kind,
                               meta=stroke.meta.copy()))
    return kept


def _audra_scorer() -> Scorer | None:
    """AuDrA's batch scorer, or None if it's turned off (AUDRA_SCORE_TURNS=0) or not installed."""
    if os.environ.get("AUDRA_SCORE_TURNS", "1") == "0":
        return None
    try:
        import audra_service
    except ImportError:
        return None
    return audra_service.score_drawings


def plan_subjects(strokes: list[Stroke], n: int, rng: random.Random, recognize: bool,
                  report: dict[str, Any]) -> tuple[list[str], list[str], bool]:
    """(subjects to try in order, alternate readings for blending, recognized?).

    Recognition: the top guess first, then the other guesses, then random ones;
    alternates are other plausible readings (recognizer.choose_alternates).
    Otherwise: n distinct random subjects and no alternates."""
    # Why subjects were picked the way they were, for the console.
    report["subjectsFrom"] = ("recognized" if recognize and strokes and recognizer.available()
                               else "off" if not recognize else "blank" if not strokes else "unavailable")
    if report["subjectsFrom"] == "recognized":
        t = time.perf_counter()
        guesses = recognizer.recognize([s.points for s in strokes])
        alternates = recognizer.choose_alternates(guesses, ALTERNATES, rng)
        report["recognition"] = {
            "guesses": [{"subject": s, "probability": p} for s, p in guesses[:recognizer.TOP_K]],
        }
        report["timings"]["recognize"] = time.perf_counter() - t
        order = [s for s, _ in guesses[:recognizer.TOP_K]]
        order += rng.sample([s for s in SUBJECTS if s not in order], max(0, n - len(order)))
        return order[:max(n, 1)], alternates, True
    return rng.sample(SUBJECTS, n), [], False


def _blend_option(ctx: DrawingContext, ai_strokes: list[Stroke], alternate: str, fraction: float,
                  rng: random.Random) -> list[Stroke]:
    """Hand `fraction` of a duel option's ink to the `alternate` reading's model."""
    nrng = np.random.default_rng(rng.getrandbits(63))
    k = latent.scale(ctx, ctx.subject, nrng)
    human = [simplify(s.points, 1.5) for s in ctx.strokes]
    [lines] = blend.handoff([[s.points for s in ai_strokes]], human, [alternate], [fraction], INK_LIMIT, k,
                            [ctx.temperature], ctx.width, ctx.height, nrng, load=latent.reader(ctx, k, nrng))
    style = ai_strokes[0]
    return [Stroke(points=p, color=style.color, size=style.size, opacity=style.opacity) for p in lines]


def generate_drawing(
    image: Image.Image,
    actions: list[dict[str, Any]],
    context_actions: list[dict[str, Any]] | None = None,
    mode: str = DEFAULT_MODE,
    rng: random.Random | None = None,
    *,
    iterations: int = DEFAULT_ITERATIONS,
    scorer: Scorer | None | str = "audra",
    report: dict[str, Any] | None = None,
    recognize: bool = True,
    objective: str = "novelty-value",
    variation: str = "latent",
) -> list[tuple[Image.Image, str, list[dict[str, Any]], str]]:
    """Return two candidates with distinct subjects, both in the chosen mode.

    Greedy returns a single candidate instead (see `_greedy`). `iterations` and
    `scorer` only affect Greedy; `objective` ("novelty-value" or "audra") is how Greedy
    picks. With `recognize`, both options draw what the drawing most looks like, each
    finished by a different alternate reading; otherwise subjects are random. Pass a
    `report` dict to collect ink, recognition, and timings. `variation` "latent" draws with
    SketchRNN's VAE guided by the drawing (drawing_models/latent.py); "handoff" uses the
    decoder-only models.
    """
    if mode not in MODELS:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(MODELS)}")
    rng = rng or random.Random()
    report = {} if report is None else report
    timings = report.setdefault("timings", {})
    report["humanInk"] = ink_length(strokes_from_actions(actions))
    strokes = strokes_from_actions(context_actions if context_actions is not None else actions)
    strokes = strokes[-MAX_CONTEXT_STROKES:]
    if mode == "greedy":
        order, alternates, recognized = plan_subjects(strokes, GREEDY_SUBJECTS, rng, recognize, report)
        return _greedy(image, strokes, order, alternates, recognized, rng, iterations, scorer, report, objective,
                       variation)

    report["inkBudget"] = INK_LIMIT
    start = time.perf_counter()
    candidates = []
    errors = []
    order, alternates, recognized = plan_subjects(strokes, min(MAX_SUBJECT_ATTEMPTS, len(SUBJECTS)), rng,
                                                  recognize, report)
    if recognized:
        order = [order[0]] + order  # both options draw the top guess (varied by blending)
    for subject in order:
        strength = rng.uniform(*latent.DUEL_STRENGTH) if variation == "latent" else 0.0
        ctx = DrawingContext.build(image, strokes, subject, rng=random.Random(rng.getrandbits(64)),
                                   variation=variation, strength=strength)
        try:
            ai_strokes, _ = MODELS[mode](ctx)
            change = None
            if recognized and alternates and ai_strokes:
                alternate = alternates[len(candidates) % len(alternates)]
                fraction = rng.uniform(*blend.DUEL_RANGE)
                ai_strokes = _blend_option(ctx, ai_strokes, alternate, fraction, rng)
                change = {"alternate": alternate, "fraction": fraction}
        except Exception as exc:  # noqa: BLE001 -- try another subject
            log.exception("drawing model %r failed for %r", mode, subject)
            errors.append(f"{subject}: {exc}")
            continue
        limited = trim_strokes(ai_strokes)
        if limited:
            if recognized:
                report["recognition"].setdefault("variations", []).append(
                    {**(change or {}), "strength": strength} if variation == "latent" else change)
            message = "The AI added to your drawing."
            candidates.append((render(image, limited, ctx.mask), message,
                               [stroke_to_action(s) for s in limited], subject))
            if len(candidates) == 2:
                timings["model"] = time.perf_counter() - start
                return candidates
        else:
            errors.append(f"{subject}: drew nothing")
    log.warning("Could not make two AI choices: %s", "; ".join(errors))
    raise RuntimeError("The AI couldn't make two choices this turn")


def _greedy(image: Image.Image, strokes: list[Stroke], subjects: list[str], alternates: list[str],
            recognized: bool, rng: random.Random, iterations: int, scorer: Scorer | None | str,
            report: dict[str, Any], objective: str, variation: str = "latent"):
    """One candidate: the most creative of `iterations` tries, using only as much ink
    as the human drew this turn. Recognized: all draw subjects[0], blended with the
    alternates. Random: spread across subjects."""
    budget = report["humanInk"]
    report["inkBudget"] = budget
    if budget < MIN_INK:
        return [(image.convert("RGB"), "You didn't draw anything this turn, so I have no ink to spend.", [], "")]
    if scorer == "audra":
        scorer = _audra_scorer()

    ctx = DrawingContext.build(image, strokes, subjects[0], rng=random.Random(rng.getrandbits(64)),
                               ink_budget=budget, iterations=max(1, iterations), subjects=subjects,
                               recognized=recognized, alternates=alternates, objective=objective,
                               variation=variation,
                               scorer=scorer, report=report)
    t = time.perf_counter()
    try:
        ai_strokes, message = MODELS["greedy"](ctx)
    except Exception as exc:  # noqa: BLE001
        log.exception("greedy model failed")
        raise RuntimeError("The AI couldn't draw this turn") from exc
    finally:
        report["timings"]["model"] = time.perf_counter() - t
    ai_strokes = trim_strokes(ai_strokes, budget)
    if not ai_strokes:
        raise RuntimeError("The AI couldn't draw this turn")

    t = time.perf_counter()
    result = render(image, ai_strokes, ctx.mask)
    report["timings"]["render"] = time.perf_counter() - t
    subject = report.pop("chosenSubject", subjects[0])  # returned in the tuple, not the report
    chosen_blend = report.pop("chosenBlend", None)
    if variation == "latent":
        g = report.get("greedy", {})
        if g.get("candidates"):
            chosen_blend = {**(chosen_blend or {}), "strength": g["candidates"][g["chosenIndex"]]["strength"]}
    if recognized:
        report["recognition"]["variations"] = [chosen_blend]
    return [(result, message, [stroke_to_action(s) for s in ai_strokes], subject)]


def score_options(image: Image.Image, options: list[tuple[Image.Image, list[dict[str, Any]]]],
                  report: dict[str, Any], scorer: Scorer | None | str = "audra") -> None:
    """Add AuDrA scores to `report` for the console, in one batch: the drawing before
    this turn, then each option (the whole drawing with it, and its AI strokes alone).
    Also records each option's ink. Never raises; failures go in report["scoringError"]."""
    report["options"] = [{"ink": ink_length(strokes_from_actions(ai)), "strokes": len(ai)}
                         for _, ai in options]
    if scorer == "audra":
        scorer = _audra_scorer()
    if scorer is None:
        report["scoringError"] = "creativity scorer unavailable"
        return
    blank = Image.new("RGB", image.size, "white")
    images = ([image.convert("RGB")] + [result.convert("RGB") for result, _ in options]
              + [render(blank, strokes_from_actions(ai)) for _, ai in options])
    t = time.perf_counter()
    try:
        scores = [float(s) for s in scorer(images)]
    except Exception:  # noqa: BLE001 -- a turn shouldn't fail because scoring did
        log.exception("AuDrA scoring failed")
        report["scoringError"] = "creativity scoring failed"
        return
    finally:
        report.setdefault("timings", {})["scoreDrawing"] = time.perf_counter() - t
    n = len(options)
    report["before"] = scores[0]
    for i, option in enumerate(report["options"]):
        option["after"], option["aiOnly"] = scores[1 + i], scores[1 + n + i]

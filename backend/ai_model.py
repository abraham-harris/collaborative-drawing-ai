"""Generate the AI's turn from the canvas.

Subjects come from recognizing the drawing (drawing_models/recognizer.py): the
AI draws what the drawing most looks like, or a less obvious reading of it. Once a
candidate's subject is chosen, that subject's model draws the whole candidate. On
a blank canvas, or with recognition off, subjects are random.

- Complete / Continue (the dueling_artists design): the AI draws RAW_CANDIDATES
  limited-ink alternatives and offers the two that look most different (HOG
  embedding distance); the human chooses one to keep.
- Greedy: the AI tries many alternatives limited to the ink the human drew this
  turn and returns the one AuDrA rates most creative, so there's nothing to choose.

`score_options` adds AuDrA scores for the console report.
"""

from __future__ import annotations

import logging
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from PIL import Image

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.metrics.pairwise import cosine_similarity

from drawing_models import (DEFAULT_MODE, MODELS, SUBJECTS, DrawingContext, Stroke, recognizer,
                            render, stroke_to_action, strokes_from_actions)
from drawing_models import latent, sketch_rnn
from drawing_models.canvas import Scorer
from drawing_models.strokes import dist, ink_length

log = logging.getLogger(__name__)


INK_LIMIT = 300.0
# Complete / Continue: generate RAW_CANDIDATES options, then keep the two that look
# most different (HOG embedding distance, as in evaluation/variety_metric.py).
RAW_CANDIDATES = 10
MAX_SUBJECT_ATTEMPTS = 15
EMBED_SIZE = (256, 256)
# Only this share of candidates (the ones that most make the drawing read as their
# subject) is eligible for the variety pick.
KEEP_TOWARD = 0.5
# ...and only if, with it, the recognizer reads the drawing as its subject at least this much.
MIN_READS = 0.2
# Models loaded (downloaded the first time) in parallel before a duel turn's candidates are drawn.
PARALLEL_LOADS = 8
# Greedy: how many candidates it tries, and how many random subjects it spreads them across.
DEFAULT_ITERATIONS = 10
GREEDY_SUBJECTS = 3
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

def _embed(image: Image.Image) -> np.ndarray:
    """Same HOG embedding as evaluation/variety_metric.py's embed_image_hog,
    adapted to take an in-memory image instead of loading one from disk."""
    arr = np.asarray(image.convert("RGB").resize(EMBED_SIZE))
    gray = rgb2gray(arr)
    return hog(gray, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), feature_vector=True)


def _most_different_pair(images: list[Image.Image], groups: list[str] | None = None,
                         allowed: list[bool] | None = None) -> tuple[tuple[int, int], float, float]:
    """((i, j), distance, average distance): the two images whose HOG embeddings are
    furthest apart (cosine distance), and the average over all pairs for comparison.
    With `groups` (e.g. each image's subject), i and j are from different groups when
    possible. With `allowed`, only allowed images are paired (if at least two are)."""
    embeddings = np.stack([_embed(image) for image in images])
    dist_matrix = 1.0 - cosine_similarity(embeddings)
    n = len(images)
    if allowed is not None and sum(allowed) < 2:
        allowed = None
    mixed = groups is not None and len({g for g, ok in zip(groups, allowed or [True] * n) if ok}) > 1
    best_pair = (0, 1)
    best_distance = -1.0
    for i in range(n):
        for j in range(i + 1, n):
            if allowed is not None and not (allowed[i] and allowed[j]):
                continue
            if mixed and groups[i] == groups[j]:
                continue
            if dist_matrix[i, j] > best_distance:
                best_distance = dist_matrix[i, j]
                best_pair = (i, j)
    average = float(dist_matrix[np.triu_indices(n, k=1)].mean())
    return best_pair, float(best_distance), average


def _pick_most_different(candidates, keep=2):
    """Given a list of (image, message, actions, subject) tuples, return the
    `keep` of them whose rendered images are most different from each other."""
    (i, j), _, _ = _most_different_pair([c[0] for c in candidates])
    return [candidates[i], candidates[j]]

def _builds_toward(scores: list[float], groups: list[str] | None = None) -> list[bool]:
    """Which candidates are eligible for the variety pick: the half whose drawing the
    recognizer reads most strongly as their own subject, and only if it reads as that
    subject at least MIN_READS. This keeps the "most different" pick from choosing
    scribbles that don't build anything.

    With `groups` (each candidate's subject), each group is judged on its own and
    always keeps its best candidate, so the pair can still be two different subjects.
    Without, at least two candidates are always eligible."""
    if groups is None:
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        keep = [False] * len(scores)
        for i in order[:max(1, math.ceil(len(scores) * KEEP_TOWARD))]:
            keep[i] = scores[i] >= MIN_READS
        if sum(keep) < 2:  # still offer a pair: the two that read best as their subjects
            keep = [i in order[:2] for i in range(len(scores))]
        return keep
    keep = [False] * len(scores)
    for g in set(groups):
        members = sorted((i for i, x in enumerate(groups) if x == g), key=lambda i: -scores[i])
        keep[members[0]] = True
        for i in members[1:max(1, math.ceil(len(members) * KEEP_TOWARD))]:
            keep[i] = scores[i] >= MIN_READS
    return keep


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
                  report: dict[str, Any]) -> tuple[list[str], bool]:
    """(subjects to try in order, recognized?).

    Recognition: the top guess first, then the other guesses, then random ones.
    Otherwise: n distinct random subjects."""
    # Why subjects were picked the way they were, for the console.
    report["subjectsFrom"] = ("recognized" if recognize and strokes and recognizer.available()
                               else "off" if not recognize else "blank" if not strokes else "unavailable")
    if report["subjectsFrom"] == "recognized":
        t = time.perf_counter()
        guesses = recognizer.recognize([s.points for s in strokes])
        report["recognition"] = {
            "guesses": [{"subject": s, "probability": p} for s, p in guesses[:recognizer.TOP_K]],
        }
        report["timings"]["recognize"] = time.perf_counter() - t
        order = [s for s, _ in guesses[:recognizer.TOP_K]]
        order += rng.sample([s for s in SUBJECTS if s not in order], max(0, n - len(order)))
        return order[:max(n, 1)], True
    return rng.sample(SUBJECTS, n), False


def choose_turn_subject(order: list[str], report: dict[str, Any], rng: random.Random) -> list[str]:
    """Pick the turn's subject from the recognizer's guesses (recognizer.choose_subject:
    usually the top guess, sometimes a less obvious one) and put it first in `order`;
    the other subjects stay as fallbacks. Records the reading for the console."""
    guesses = [(g["subject"], g["probability"]) for g in report["recognition"]["guesses"]]
    chosen = recognizer.choose_subject(guesses, rng)
    report["recognition"]["reading"] = "obvious" if chosen == order[0] else "reinterpretation"
    return [chosen] + [s for s in order if s != chosen]


def _preload(subjects: list[str], variation: str) -> None:
    """Load the subjects' SketchRNN models in parallel. Failures are ignored here;
    they surface (and that subject is skipped) when it's drawn."""
    kind = "vae" if variation == "latent" else "gen"

    def load(subject: str) -> None:
        try:
            sketch_rnn.load(subject, kind)
        except Exception:  # noqa: BLE001
            pass
    if len(subjects) > 1:
        with ThreadPoolExecutor(min(PARALLEL_LOADS, len(subjects))) as pool:
            list(pool.map(load, subjects))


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
    variation: str = "handoff",
) -> list[tuple[Image.Image, str, list[dict[str, Any]], str]]:
    """Return two candidates in the chosen mode: the two most visually different of
    RAW_CANDIDATES tries (HOG embedding distance).

    Greedy returns a single candidate instead (see `_greedy`). `iterations` and
    `scorer` only affect Greedy; `objective` ("novelty-value" or "audra") is how Greedy
    picks. With `recognize`, the tries alternate between what the drawing most looks
    like (the obvious reading) and one less obvious reading (recognizer.choose_reinterpretation),
    and the player gets the most different pair of the two subjects. Greedy instead draws
    one subject (choose_turn_subject) and keeps the most creative try. Otherwise each try is a different random subject. Pass a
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
        order, recognized = plan_subjects(strokes, GREEDY_SUBJECTS, rng, recognize, report)
        if recognized:
            order = choose_turn_subject(order, report, rng)
        return _greedy(image, strokes, order, recognized, rng, iterations, scorer, report, objective, variation)

    report["inkBudget"] = INK_LIMIT
    start = time.perf_counter()
    candidates = []
    changes = []  # each candidate's variation, for the console
    errors = []
    failed = set()
    order, recognized = plan_subjects(strokes, min(MAX_SUBJECT_ATTEMPTS, len(SUBJECTS)), rng, recognize, report)
    top = order[0]
    if recognized:
        # Two topics: the candidates alternate between the obvious reading (the top
        # guess) and one less obvious reading for this turn. The other guesses are
        # fallbacks if either can't draw.
        guesses = [(g["subject"], g["probability"]) for g in report["recognition"]["guesses"]]
        other = recognizer.choose_reinterpretation(guesses, rng)
        pair = [top, other] if other else [top]
        order = pair * math.ceil(RAW_CANDIDATES / len(pair)) + [s for s in order if s not in pair]

    def attempt(subject: str, seed: int, strength: float):
        """One candidate, drawn entirely by `subject`'s model: (rendered image, message,
        actions, subject) and its variation, or None if it drew nothing."""
        ctx = DrawingContext.build(image, strokes, subject, rng=random.Random(seed),
                                   variation=variation, strength=strength, ink_budget=INK_LIMIT)
        ai_strokes, _ = MODELS[mode](ctx)
        limited = trim_strokes(ai_strokes)
        if not limited:
            return None
        candidate = (render(image, limited, ctx.mask), "The AI added to your drawing.",
                     [stroke_to_action(s) for s in limited], subject)
        return candidate, ({"strength": strength} if variation == "latent" else None)

    # With random subjects a turn needs up to RAW_CANDIDATES different models: load
    # (and on first use download) them in parallel. Drawing itself stays sequential;
    # numpy already uses several cores per candidate.
    _preload(list(dict.fromkeys(order[:RAW_CANDIDATES])), variation)
    for subject in order:
        if len(candidates) == RAW_CANDIDATES:
            break
        if subject in failed:
            continue
        strength = rng.uniform(*latent.DUEL_STRENGTH) if variation == "latent" else 0.0
        try:
            result = attempt(subject, rng.getrandbits(64), strength)
        except Exception as exc:  # noqa: BLE001 -- try another subject
            log.exception("drawing model %r failed for %r", mode, subject)
            errors.append(f"{subject}: {exc}")
            failed.add(subject)
            continue
        if result is None:
            errors.append(f"{subject}: drew nothing")
            continue
        candidates.append(result[0])
        changes.append(result[1])
    timings["model"] = time.perf_counter() - start
    if len(candidates) < 2:
        log.warning("Could not make two AI choices: %s", "; ".join(errors))
        raise RuntimeError("The AI couldn't make two choices this turn")

    # Builds toward its subject? How strongly the recognizer reads the drawing as each
    # candidate's subject, before and with the candidate's strokes.
    t = time.perf_counter()
    toward = None
    if recognizer.available():
        human = [s.points for s in strokes]
        before = dict(recognizer.recognize(human)) if human else {}
        toward = [(before.get(c[3], 0.0),
                   dict(recognizer.recognize(human + [s.points for s in strokes_from_actions(c[2])]))
                   .get(c[3], 0.0)) for c in candidates]
    timings["toward"] = time.perf_counter() - t

    # The two options are always different subjects (when at least two drew).
    t = time.perf_counter()
    subjects = [c[3] for c in candidates]
    allowed = _builds_toward([after for _, after in toward], subjects if recognized else None) if toward else None
    (i, j), distance, average = _most_different_pair([c[0] for c in candidates], subjects, allowed)
    timings["variety"] = time.perf_counter() - t
    report["variety"] = {"candidates": len(candidates), "eligible": sum(allowed) if allowed else len(candidates),
                         "distance": distance, "averageDistance": average}
    if rng.random() < 0.5:  # so the obvious reading isn't always option 1
        i, j = j, i
    if toward:
        report["toward"] = [{"subject": candidates[x][3], "before": toward[x][0], "after": toward[x][1]}
                            for x in (i, j)]
    if recognized:
        report["recognition"]["variations"] = [changes[i], changes[j]]
        report["recognition"]["readings"] = ["obvious" if candidates[x][3] == top else "reinterpretation"
                                             for x in (i, j)]
    return [candidates[i], candidates[j]]


def _greedy(image: Image.Image, strokes: list[Stroke], subjects: list[str],
            recognized: bool, rng: random.Random, iterations: int, scorer: Scorer | None | str,
            report: dict[str, Any], objective: str, variation: str = "handoff"):
    """One candidate: the most creative of `iterations` tries, using only as much ink
    as the human drew this turn. Recognized: all draw subjects[0]. Random: spread
    across subjects."""
    budget = report["humanInk"]
    report["inkBudget"] = budget
    if budget < MIN_INK:
        return [(image.convert("RGB"), "You didn't draw anything this turn, so I have no ink to spend.", [], "")]
    if scorer == "audra":
        scorer = _audra_scorer()

    ctx = DrawingContext.build(image, strokes, subjects[0], rng=random.Random(rng.getrandbits(64)),
                               ink_budget=budget, iterations=max(1, iterations), subjects=subjects,
                               recognized=recognized, objective=objective,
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
    variation_info = None
    g = report.get("greedy", {})
    if variation == "latent" and g.get("candidates"):
        variation_info = {"strength": g["candidates"][g["chosenIndex"]]["strength"]}
    if recognized:
        report["recognition"]["variations"] = [variation_info]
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

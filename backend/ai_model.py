"""Generate two limited-ink alternatives from the same canvas."""

from __future__ import annotations

import logging
import random
from typing import Any

from PIL import Image

import numpy as np
from skimage.feature import hog
from skimage.color import rgb2gray
from sklearn.metrics.pairwise import cosine_similarity

EMBED_SIZE = (256, 256)
from drawing_models import (DEFAULT_MODE, MODELS, SUBJECTS, DrawingContext, Stroke,
                            render, stroke_to_action, strokes_from_actions)
from drawing_models.strokes import dist

log = logging.getLogger(__name__)


INK_LIMIT = 300.0
MAX_SUBJECT_ATTEMPTS = 15
RAW_CANDIDATES = 10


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


def _pick_most_different(candidates, keep=2):
    """Given a list of (image, message, actions, subject) tuples, return the
    `keep` of them whose rendered images are most different from each other."""
    embeddings = np.stack([_embed(c[0]) for c in candidates])
    dist_matrix = 1.0 - cosine_similarity(embeddings)
    n = len(candidates)
    # print("  all pairwise distances:", dist_matrix[np.triu_indices(n, k=1)])
    best_pair = None

    n = len(candidates)
    best_pair = None
    best_distance = -1.0
    for i in range(n):
        for j in range(i + 1, n):
            if dist_matrix[i, j] > best_distance:
                best_distance = dist_matrix[i, j]
                best_pair = (i, j)

    i, j = best_pair
    # print(f"  chose pair {best_pair} out of {n} candidates, distance={best_distance:.4f}")
    return [candidates[i], candidates[j]]

def generate_drawing(
    image: Image.Image,
    actions: list[dict[str, Any]],
    context_actions: list[dict[str, Any]] | None = None,
    mode: str = DEFAULT_MODE,
    rng: random.Random | None = None,
) -> list[tuple[Image.Image, str, list[dict[str, Any]], str]]:
    """Return two candidates with distinct random subjects, both in the chosen mode."""
    if mode not in MODELS:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(MODELS)}")
    rng = rng or random.Random()
    candidates = []
    errors = []
    strokes = strokes_from_actions(context_actions if context_actions is not None else actions)
    for subject in rng.sample(SUBJECTS, min(MAX_SUBJECT_ATTEMPTS, len(SUBJECTS))):
        ctx = DrawingContext.build(image, strokes, subject,
                                   rng=random.Random(rng.getrandbits(64)))
        try:
            ai_strokes, _ = MODELS[mode](ctx)
        except Exception as exc:  # noqa: BLE001 -- try another subject
            log.exception("drawing model %r failed for %r", mode, subject)
            errors.append(f"{subject}: {exc}")
            continue
        limited = trim_strokes(ai_strokes)
        if limited:
            message = "The AI added to your drawing."
            candidates.append((render(image, limited), message,
                               [stroke_to_action(s) for s in limited], subject))
            if len(candidates) == RAW_CANDIDATES:
                break
        else:
            errors.append(f"{subject}: drew nothing")
    if len(candidates) < 2:
        log.warning("Could not make two AI choices: %s", "; ".join(errors))
        raise RuntimeError("The AI couldn't make two choices this turn")

    return _pick_most_different(candidates, keep=2)

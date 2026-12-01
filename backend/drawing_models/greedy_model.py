"""GREEDY: try many limited-ink additions, keep the most creative one.

Each turn the AI may use only as much ink (px of line) as the human drew this
turn, split between strokes however the drawing it generates splits it.

1. Generate `ctx.iterations` candidates with SketchRNN in one batch per strategy:
   - complete: read the whole drawing, then add new strokes
   - continue: read the drawing with the pen held down at the end of one of the
     human's strokes, extend that line, then keep drawing
   Temperatures are spread from cautious to adventurous. Each candidate stops
   when it runs out of ink and is trimmed to exactly the budget.
   With recognition (ctx.recognized), every candidate draws what the drawing
   most looks like, and most of them hand part of their ink (up to 40%) to the
   model for another plausible reading (see blend.py). With random subjects,
   candidates are spread across a few random subjects instead.
2. Score every candidate as part of the whole drawing:
   - value: AuDrA's creativity rating, and how clearly the drawing still reads
     as the subject (recognizer probability)
   - novelty: how surprising the candidate's strokes are to the subject's own
     SketchRNN model, given the drawing so far (mean negative log-likelihood)
3. Keep the best by `ctx.objective`: "novelty-value" (both terms normalized
   within this turn's candidates, combined as value^(1-w) * novelty^w) or
   "audra" (AuDrA alone, the original behavior). Greedy: best next step, no lookahead.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import blend, latent, recognizer, sketch_rnn
from .canvas import DrawingContext, render
from .strokes import Point, Stroke, path_length, simplify, trim_to_length

TEMPERATURES = (0.2, 0.9)   # range spread across the candidates
MIN_INK = 3.0               # px; ignore candidates that drew (almost) nothing
MAX_CONTINUE_GROUPS = 2     # human strokes to try extending per turn
OBJECTIVES = ("novelty-value", "audra")
NOVELTY_WEIGHT = 0.5        # w in value^(1-w) * novelty^w
FLOOR = 0.05                # keeps a 0 on one term from zeroing the product


def _strategies(n: int, human: list[list[Point]], rng) -> list[tuple[str, int | None, int]]:
    """Split n candidates: about half "complete", the rest extending up to two human strokes
    (the most recent one, plus one other picked at random)."""
    targets = [len(human) - 1]
    if len(human) > 1:
        targets.append(rng.randrange(len(human) - 1))
    targets = targets[:MAX_CONTINUE_GROUPS]
    n_complete = math.ceil(n / 2) if n > 1 else 1
    groups = [("complete", None, n_complete)]
    rest = n - n_complete
    for g, i in enumerate(targets):
        share = rest // len(targets) + (1 if g < rest % len(targets) else 0)
        if share:
            groups.append(("continue", i, share))
    return groups


def _generate_candidates(subject: str, n: int, temps: list[float], ctx: DrawingContext,
                         human: list[list[Point]], budget: float, nrng: np.random.Generator,
                         strengths: list[float] | None = None):
    """n candidates for one subject, using temperatures from `temps`. In latent mode each
    candidate's VAE is guided by the drawing's encoding mixed by its own `strengths` value."""
    model, k = latent.drawing_model(ctx, nrng, subject, 0.0)
    strengths = list(strengths or [0.0] * n)
    candidates = []
    for strategy, target, count in _strategies(n, human, ctx.rng):
        lines = human if target is None else [h for j, h in enumerate(human) if j != target] + [human[target]]
        scaled = [[(x / k, y / k) for x, y in h] for h in lines]
        group_temps, temps = temps[:count], temps[count:]
        group_strengths, strengths = strengths[:count], strengths[count:]
        if ctx.variation == "latent":
            vae = sketch_rnn.load(subject, "vae")
            zs = [latent.latent_vector(ctx, subject, k, s, nrng) for s in group_strengths]
            cursor = vae.prime_batch([scaled] * count, hold_last=target is not None, z=zs)
        else:
            cursor = model.prime(scaled, hold_last=target is not None)
        origin = lines[0][0]
        sketches = model.generate_batch(cursor, group_temps, nrng, stop_length=budget / k)
        for temperature, strength, sk in zip(group_temps, group_strengths, sketches):
            new = [[(min(max(origin[0] + x * k, 0.0), ctx.width), min(max(origin[1] + y * k, 0.0), ctx.height))
                    for x, y in s] for s in sk.strokes]
            new = trim_to_length(new, budget)
            ink = sum(path_length(s) for s in new)
            if ink >= MIN_INK:
                candidates.append({"subject": subject, "strategy": strategy, "extends": target,
                                   "temperature": float(temperature), "lines": new, "ink": ink, "k": k,
                                   "strength": float(strength), "alternate": None, "fraction": 0.0})
    return candidates


def _blend(candidates: list[dict], ctx: DrawingContext, human: list[list[Point]], budget: float,
           nrng: np.random.Generator) -> None:
    """Hand part of most candidates' ink to the alternate readings (in place)."""
    n = len(candidates)
    fractions = list(np.linspace(0.0, blend.MAX_FRACTION, n)) if n > 1 else [blend.MAX_FRACTION / 2]
    ctx.rng.shuffle(fractions)
    alternates = [ctx.alternates[i % len(ctx.alternates)] if f > 0 else None for i, f in enumerate(fractions)]
    k = candidates[0]["k"]
    rows = blend.handoff([c["lines"] for c in candidates], human, alternates, fractions, budget,
                         k, [c["temperature"] for c in candidates], ctx.width, ctx.height, nrng,
                         load=latent.reader(ctx, k, nrng))
    for c, lines, alt, f in zip(candidates, rows, alternates, fractions):
        c.update(lines=lines, ink=sum(path_length(s) for s in lines), alternate=alt, fraction=float(f) if alt else 0.0)


def _surprises(ctx: DrawingContext, candidates: list[dict], human: list[list[Point]]) -> list[float]:
    """Novelty: how unexpected each candidate is to its subject's model, after reading the drawing.
    In latent mode that's the VAE guided by the drawing's own encoding (no variation)."""
    out = [0.0] * len(candidates)
    groups: dict[tuple[str, float], list[int]] = defaultdict(list)
    for i, c in enumerate(candidates):
        groups[(c["subject"], c["k"])].append(i)
    origin = human[0][0]
    for (subject, k), idx in groups.items():
        if ctx.variation == "latent":
            model = sketch_rnn.Guided(sketch_rnn.load(subject, "vae"), latent.latent_vector(ctx, subject, k, 0.0, None))
        else:
            model = sketch_rnn.load(subject)
        cursor = model.prime([[(x / k, y / k) for x, y in h] for h in human])
        additions = [[[((x - origin[0]) / k, (y - origin[1]) / k) for x, y in s] for s in candidates[i]["lines"]]
                     for i in idx]
        for i, s in zip(idx, model.surprise_batch(cursor, additions)):
            out[i] = float(s)
    return out


def _recognizability(ctx: DrawingContext, candidates: list[dict]) -> list[float | None]:
    """Value: how clearly the drawing, with each candidate added, reads as the candidate's subject."""
    if not recognizer.available():
        return [None] * len(candidates)
    drawn = [s.points for s in ctx.strokes]
    out = []
    for c in candidates:
        probs = dict(recognizer.recognize(drawn + c["lines"]))
        out.append(probs.get(c["subject"], 0.0))
    return out


def _normalize(values: list[float | None]) -> list[float] | None:
    """Min-max scale to [0, 1] within this turn's candidates (None if there's no data)."""
    known = [v for v in values if v is not None]
    if not known:
        return None
    lo, hi = min(known), max(known)
    return [0.5 if v is None or hi == lo else (v - lo) / (hi - lo) for v in values]


def _creativity(audra: list[float | None], recog: list[float | None], surprise: list[float]):
    """value, novelty, and combined creativity per candidate (all in [0, 1])."""
    parts = [p for p in (_normalize(audra), _normalize(recog)) if p is not None]
    value = [sum(p[i] for p in parts) / len(parts) for i in range(len(surprise))] if parts else [0.5] * len(surprise)
    novelty = _normalize(surprise) or [0.5] * len(surprise)
    combined = [(FLOOR + v) ** (1 - NOVELTY_WEIGHT) * (FLOOR + n) ** NOVELTY_WEIGHT for v, n in zip(value, novelty)]
    return value, novelty, combined


def generate(ctx: DrawingContext) -> tuple[list[Stroke], str]:
    budget = ctx.ink_budget or 0.0
    report = ctx.report.setdefault("greedy", {"candidates": [], "iterations": ctx.iterations})
    report["objective"] = ctx.objective
    if budget < MIN_INK or not ctx.strokes:
        return [], "You didn't draw anything this turn, so I have no ink to spend."

    nrng = np.random.default_rng(ctx.rng.getrandbits(63))
    human = [simplify(s.points, 1.5) for s in ctx.strokes]
    style = ctx.ai_style()
    timings = ctx.report.setdefault("timings", {})

    t = time.perf_counter()
    temps = list(np.linspace(*TEMPERATURES, ctx.iterations))
    ctx.rng.shuffle(temps)
    # Latent variation dial: spread from 0 (faithful to the drawing) to latent.MAX_STRENGTH.
    strengths = list(np.linspace(0.0, latent.MAX_STRENGTH, ctx.iterations)) if ctx.variation == "latent" else None
    if strengths:
        ctx.rng.shuffle(strengths)
    blending = ctx.recognized and bool(ctx.alternates)
    # Recognition: every candidate starts as the recognized subject. Random: spread across subjects.
    subjects = [ctx.subject] if blending else (ctx.subjects or [ctx.subject])
    preload = subjects + (ctx.alternates if blending else [])
    if len(preload) > 1:  # download/load several subjects' weights at once
        with ThreadPoolExecutor(len(preload)) as pool:
            kind = "vae" if ctx.variation == "latent" else "gen"
            list(pool.map(lambda s: sketch_rnn.load(s, kind), preload))
    candidates = []
    for g, subject in enumerate(subjects):
        n = ctx.iterations // len(subjects) + (1 if g < ctx.iterations % len(subjects) else 0)
        if n:
            group_temps, temps = temps[:n], temps[n:]
            group_strengths = strengths[:n] if strengths else None
            strengths = strengths[n:] if strengths else None
            candidates += _generate_candidates(subject, n, group_temps, ctx, human, budget, nrng, group_strengths)
    timings["generate"] = time.perf_counter() - t
    if not candidates:
        return [], ""
    if blending:
        t = time.perf_counter()
        _blend(candidates, ctx, human, budget, nrng)
        candidates = [c for c in candidates if c["ink"] >= MIN_INK]
        timings["blend"] = time.perf_counter() - t

    # Value part 1: AuDrA scores every candidate as part of the whole drawing, in one batch.
    t = time.perf_counter()
    audra: list[float | None] = [None] * len(candidates)
    if ctx.scorer is not None:
        images = [render(ctx.image, [Stroke(points=p, **style) for p in c["lines"]], ctx.mask, supersample=1)
                  for c in candidates]
        timings["renderCandidates"] = time.perf_counter() - t
        t = time.perf_counter()
        try:
            audra = [float(s) for s in ctx.scorer(images)]
        except Exception as exc:  # noqa: BLE001 -- still take a turn, just without AuDrA
            report["scoringError"] = str(exc) or type(exc).__name__
        timings["scoreCandidates"] = time.perf_counter() - t
    else:
        report["scoringError"] = "creativity scorer unavailable"

    # Value part 2 (recognizability) and novelty (surprise).
    t = time.perf_counter()
    recog = _recognizability(ctx, candidates)
    surprise = _surprises(ctx, candidates, human)
    value, novelty, combined = _creativity(audra, recog, surprise)
    timings["novelty"] = time.perf_counter() - t

    scored = [s for s in audra if s is not None]
    if ctx.objective == "audra":
        best = max(range(len(candidates)), key=lambda i: audra[i]) if scored else 0
    else:
        best = max(range(len(candidates)), key=lambda i: combined[i])
    chosen = candidates[best]
    show_subjects = ctx.recognized  # with random subjects they stay hidden, as in the original duel
    report.update({
        "candidates": [{
            "strategy": c["strategy"], "extends": c["extends"], "temperature": c["temperature"], "ink": c["ink"],
            "score": a, "recognizability": r, "surprise": s, "value": v, "novelty": n, "creativity": cr,
            "strength": c.get("strength", 0.0),
            "blend": ({"alternate": c["alternate"] if show_subjects else None, "fraction": c["fraction"]}
                      if c["alternate"] else None),
        } for c, a, r, s, v, n, cr in zip(candidates, audra, recog, surprise, value, novelty, combined)],
        "averageScore": sum(scored) / len(scored) if scored else None,
        "averageSurprise": sum(surprise) / len(surprise),
        "chosenIndex": best,
        "chosenScore": audra[best],
    })
    ctx.report["chosenSubject"] = chosen["subject"]
    if chosen["alternate"]:
        ctx.report["chosenBlend"] = {"alternate": chosen["alternate"], "fraction": chosen["fraction"]}

    how = "new strokes" if chosen["strategy"] == "complete" else "extending one of your lines"
    if show_subjects:
        name = chosen["subject"].replace("_", " ")
        how = f"a {name}" + (f" finished as a {chosen['alternate'].replace('_', ' ')}" if chosen["alternate"] else "") + f", {how}"
    if ctx.objective == "audra":
        verdict = f"one AuDrA rated most creative ({audra[best]:.2f})" if scored else "first (unscored)"
    else:
        verdict = "one with the best balance of novelty and value"
    return ([Stroke(points=p, **style) for p in chosen["lines"]],
            f"I tried {len(candidates)} ways to spend {budget:.0f}px of ink and kept the {verdict}: {how}.")

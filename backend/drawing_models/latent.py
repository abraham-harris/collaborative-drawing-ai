"""Drawing-aware models: SketchRNN's VAE, guided by an encoding of the drawing so far.

With ctx.variation == "latent", every mode draws with the subject's VAE decoder
instead of the decoder-only model. The VAE's encoder first summarizes the
drawing on the canvas as a latent vector, so the AI continues *this* drawing
rather than a generic one. Two ideas from Google's sketch-rnn demos:

- Variation dial (interpolation demo): the latent vector is mixed (slerp) from
  the drawing's own encoding toward a random one by `strength`: 0 = faithful to
  the drawing, 0.3 = a noticeably different take on it.
- Reinterpretation ("draw a cat, have a crab model generate cat-like crabs"):
  an alternate reading's model encodes the same drawing with its own encoder,
  so it finishes the AI's line as, say, a tiger shaped like the drawing.

With ctx.variation == "handoff", the decoder-only models are used as before.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import sketch_rnn
from .strokes import simplify

if TYPE_CHECKING:
    from .canvas import DrawingContext

VARIATIONS = ("latent", "handoff")
MAX_STRENGTH = 0.4           # Greedy spreads candidates from 0 up to this
DUEL_STRENGTH = (0.1, 0.35)  # each duel option draws a random strength in this range


def _prior(vae: sketch_rnn.SketchRNN) -> sketch_rnn.Guided:
    """The VAE with z = 0 (the center of its latent space), to measure its typical drawing size."""
    return sketch_rnn.Guided(vae, np.zeros(vae.z_size, np.float32), "prior")


def scale(ctx: "DrawingContext", subject: str, nrng: np.random.Generator) -> float:
    """Canvas px per model unit for `subject` (see sketch_rnn.canvas_scale)."""
    box = ctx.user_box()
    size = max(box[2] - box[0], box[3] - box[1]) if box else 0.0
    model = _prior(sketch_rnn.load(subject, "vae")) if ctx.variation == "latent" else sketch_rnn.load(subject)
    return sketch_rnn.canvas_scale(model, size, min(ctx.width, ctx.height), nrng)


def encoding(ctx: "DrawingContext", subject: str, k: float) -> np.ndarray | None:
    """The subject's VAE encoder's latent mean for the drawing so far (None on a blank canvas)."""
    if not ctx.strokes:
        return None
    key = (subject, round(k, 6))
    if key not in ctx.encodings:
        lines = [[(x / k, y / k) for x, y in simplify(s.points, 1.5)] for s in ctx.strokes]
        ctx.encodings[key] = sketch_rnn.load(subject, "vae").encode(lines)[0]
    return ctx.encodings[key]


def latent_vector(ctx: "DrawingContext", subject: str, k: float, strength: float,
                  nrng: np.random.Generator | None) -> np.ndarray:
    """The drawing's encoding, mixed toward a random latent vector by `strength`
    (a random vector on a blank canvas)."""
    mu = encoding(ctx, subject, k)
    if mu is not None and strength == 0:
        return mu
    rng = nrng if nrng is not None else np.random.default_rng()
    noise = rng.standard_normal(sketch_rnn.load(subject, "vae").z_size).astype(np.float32)
    return noise if mu is None else sketch_rnn.slerp(mu, noise, strength)


def drawing_model(ctx: "DrawingContext", nrng: np.random.Generator, subject: str | None = None,
                  strength: float | None = None):
    """(model, k) for a subject: a VAE guided by the drawing (latent) or the decoder-only
    model (handoff). The model has prime/generate_batch/surprise_batch either way."""
    subject = subject or ctx.subject
    k = scale(ctx, subject, nrng)
    if ctx.variation != "latent":
        return sketch_rnn.load(subject), k
    z = latent_vector(ctx, subject, k, ctx.strength if strength is None else strength, nrng)
    return sketch_rnn.Guided(sketch_rnn.load(subject, "vae"), z), k


def reader(ctx: "DrawingContext", k: float, nrng: np.random.Generator):
    """Model factory for blend.handoff's alternate readings at scale k: in latent mode,
    each alternate's VAE reads the drawing with its own encoder ("cat-like crabs")."""
    if ctx.variation != "latent":
        return sketch_rnn.load

    def load(subject: str):
        return sketch_rnn.Guided(sketch_rnn.load(subject, "vae"), latent_vector(ctx, subject, k, 0.0, nrng))
    return load

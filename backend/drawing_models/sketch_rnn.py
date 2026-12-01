"""SketchRNN (Ha & Eck, 2018, https://arxiv.org/abs/1704.03477) decoder in numpy.

Google trained these models on the Quick, Draw! dataset, one per category, and
hosts the weights publicly. This is a port of the magenta-js inference code
(magenta-js/sketch/src/sketch_rnn/model.ts): an LSTM reads pen movements one
at a time and outputs a probability distribution over the next movement.

Coordinates in this module are "data units": the space the Quick Draw
drawings were recorded in, where a whole drawing spans roughly 100-250 units.
Callers scale the results to canvas pixels.

Speed: several alternative drawings are sampled as one batch (one matrix
multiply per step for all of them), and decoded weights are cached as .npz
so loading a subject the second time skips the 11 MB JSON parse.

Besides drawing, a model can say how *surprising* some strokes are to it
(`surprise_batch`): the average negative log-likelihood of each pen move under
its own predictions. Greedy uses that as a novelty score.

Two kinds of pretrained model are hosted per category:
- "gen" (.gen.json): the decoder only, as described above.
- "vae" (.vae.json): also an encoder that summarizes a whole drawing as a
  128-number latent vector z (`encode`), and a decoder that is guided by z: z
  sets its starting memory and is fed in with every pen move. Mixing z vectors
  (`slerp`) gives smooth variations, as in Google's interpolation demo. This
  follows sketch-rnn-js (tensorflow/magenta-demos, lib/sketch_rnn.js).
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import threading
import urllib.request
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# "large_models" use a 1024-unit LSTM (~11 MB per category); "models" use 512 units (~3 MB).
MODEL_URL = "https://storage.googleapis.com/quickdraw-models/sketchRNN/{size}/{name}.{kind}.json"
MODEL_SIZE = os.environ.get("SKETCH_RNN_SIZE", "large_models")
CACHE_DIR = os.path.join(tempfile.gettempdir(), "sketch_rnn_cache")
MAX_MODELS_IN_MEMORY = 12  # at least RAW_CANDIDATES, so a random-subject duel turn fits
N_MIXTURE = 20

Polyline = list[tuple[float, float]]


def _decode(b64: str, shape: list[int]) -> np.ndarray:
    """Weights are int16 arrays, base64 encoded, scaled to [-10, 10]."""
    raw = np.frombuffer(base64.b64decode(b64), dtype="<i2").astype(np.float32)
    return (raw * (10.0 / 32767.0)).reshape(shape)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax_rows(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _sample_rows(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One categorical sample per row of probabilities."""
    idx = (np.cumsum(p, axis=1) < rng.random((p.shape[0], 1))).sum(axis=1)
    return np.minimum(idx, p.shape[1] - 1)


@dataclass
class Sketch:
    """A generated drawing: polylines in data units, starting at the pen origin."""

    strokes: list[Polyline]
    finished: bool  # the model chose to stop (vs. hitting the step limit)


class SketchRNN:
    def __init__(self, info: dict, out_w: np.ndarray, out_b: np.ndarray,
                 kernel: np.ndarray, bias: np.ndarray, vae: dict[str, np.ndarray] | None = None):
        self.info = info
        self.name: str = info["name"]
        self.scale_factor: float = float(info["scale_factor"])
        self.max_seq_len: int = int(info["max_seq_len"])
        self.out_b, self.bias = out_b, bias
        # Stored transposed: this OpenBLAS build multiplies a small batch by a wide
        # matrix ~10x faster as (W^T @ X^T)^T than as X @ W.
        self.out_w_t = np.ascontiguousarray(out_w.T)
        self.kernel_t = np.ascontiguousarray(kernel.T)
        self.units: int = out_w.shape[0]
        # VAE only: encoder LSTMs (forward/backward kernels, transposed), the mu/sigma
        # heads, and the z -> initial decoder state layer.
        self.vae = vae
        self.z_size: int = vae["init_w"].shape[0] if vae else 0

    @property
    def kind(self) -> str:
        return "vae" if self.vae else "gen"

    @classmethod
    def from_spec(cls, spec: list) -> "SketchRNN":
        """Build from Google's .gen.json or .vae.json: [info, weight shapes, base64 weights]."""
        info, dims, weights = spec
        w = [_decode(b64, shape) for b64, shape in zip(weights, dims)]
        # TF's BasicLSTMCell multiplies [input, hidden] by one stacked kernel.
        if info.get("mode") in (2, "gen"):
            return cls(info, w[0], w[1], np.concatenate([w[2], w[3]], 0), w[4])
        vae = {
            "fw_t": np.ascontiguousarray(np.concatenate([w[0], w[1]], 0).T), "fw_b": w[2],
            "bw_t": np.ascontiguousarray(np.concatenate([w[3], w[4]], 0).T), "bw_b": w[5],
            "mu_w": w[6], "mu_b": w[7], "sigma_w": w[8], "sigma_b": w[9],
            "init_w": w[10], "init_b": w[11],
        }
        return cls(info, w[12], w[13], np.concatenate([w[14], w[15]], 0), w[16], vae)

    def arrays(self) -> dict[str, np.ndarray]:
        """Everything needed to rebuild the model (for the .npz cache)."""
        return {"out_w_t": self.out_w_t, "out_b": self.out_b, "kernel_t": self.kernel_t, "bias": self.bias,
                **({f"vae_{k}": v for k, v in self.vae.items()} if self.vae else {})}

    @classmethod
    def from_arrays(cls, info: dict, a) -> "SketchRNN":
        vae = {k[4:]: a[k] for k in a.files if k.startswith("vae_")} or None
        return cls(info, a["out_w_t"].T, a["out_b"], a["kernel_t"].T, a["bias"], vae)

    # --- the network -------------------------------------------------------------

    def zero_state(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(self.units, np.float32), np.zeros(self.units, np.float32)

    def _lstm(self, x: np.ndarray, c: np.ndarray, h: np.ndarray,
              z: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """One decoder LSTM step for a batch: x (n, 5) in model units, c and h (n, units).
        A VAE decoder also takes each row's latent vector z (n, z_size) as input."""
        if self.vae is not None:
            x = np.concatenate([x, z], axis=1)
        return _lstm_cell(self.kernel_t, self.bias, x, c, h)

    def update(self, stroke: list[float], state: tuple[np.ndarray, np.ndarray],
               z: np.ndarray | None = None):
        """Feed one [dx, dy, pen_down, pen_up, end] step (data units) into the LSTM."""
        x = np.array([[stroke[0] / self.scale_factor, stroke[1] / self.scale_factor,
                       stroke[2], stroke[3], stroke[4]]], np.float32)
        c, h = self._lstm(x, state[0][None], state[1][None], None if z is None else z[None])
        return c[0], h[0]

    def _start(self, z: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """State before the first pen move. gen: read the start token [0,0,1,0,0] from
        zeros. vae: z sets the initial memory, then read [0,0,0,0,0] (as sketch-rnn-js decode)."""
        if self.vae is None:
            return self.update([0, 0, 1, 0, 0], self.zero_state())
        z = self._z(z)
        init = np.tanh(z @ self.vae["init_w"] + self.vae["init_b"]).astype(np.float32)
        return self.update([0, 0, 0, 0, 0], (init[:self.units], init[self.units:]), z)

    def _z(self, z: np.ndarray | None) -> np.ndarray:
        return np.zeros(self.z_size, np.float32) if z is None else np.asarray(z, np.float32)

    def encode(self, lines: list[Polyline]) -> tuple[np.ndarray, np.ndarray]:
        """VAE only: summarize a drawing (data units) as the mean and spread of its latent
        vector, by reading its pen moves forward and backward."""
        if self.vae is None:
            raise ValueError(f"{self.name} is a decoder-only model; load it with kind='vae'")
        seq = _to_steps(lines, lines[0][0], False) + [[0.0, 0.0, 0.0, 0.0, 1.0]]
        x = np.array(seq, np.float32)
        x[:, :2] /= self.scale_factor
        v = self.vae
        n_enc = v["fw_t"].shape[0] // 4

        def read(kernel_t, bias, steps):
            c = h = np.zeros((1, n_enc), np.float32)
            for step in steps:
                c, h = _lstm_cell(kernel_t, bias, step[None], c, h)
            return h[0]

        out = np.concatenate([read(v["fw_t"], v["fw_b"], x), read(v["bw_t"], v["bw_b"], x[::-1])])
        mu = out @ v["mu_w"] + v["mu_b"]
        sigma = np.sqrt(np.exp(out @ v["sigma_w"] + v["sigma_b"]))
        return mu.astype(np.float32), sigma.astype(np.float32)

    def _sample_batch(self, h: np.ndarray, temps: np.ndarray, rng: np.random.Generator):
        """Sample the next move for each row of h from the mixture density output.
        Returns (dx, dy) in model units and the pen index (0 down, 1 up, 2 end)."""
        z = (self.out_w_t @ h.T).T + self.out_b
        pen_logits, rest = z[:, :3], z[:, 3:]
        pi, mu_x, mu_y, s_x, s_y, corr = np.split(rest, 6, axis=1)
        discrete = (0.5 + temps * 0.5)[:, None]
        pen = _softmax_rows(pen_logits / discrete)
        k = _sample_rows(_softmax_rows(pi / discrete), rng)
        rows = np.arange(h.shape[0])
        sqrt_t = np.sqrt(temps)
        sx, sy = np.exp(s_x[rows, k]) * sqrt_t, np.exp(s_y[rows, k]) * sqrt_t
        rho = np.tanh(corr[rows, k])
        z1, z2 = rng.standard_normal((2, h.shape[0]))
        dx = np.sqrt(1 - rho ** 2) * sx * z1 + rho * sx * z2 + mu_x[rows, k]
        dy = sy * z2 + mu_y[rows, k]
        return dx, dy, _sample_rows(pen, rng)

    def _log_prob(self, h: np.ndarray, step: np.ndarray) -> np.ndarray:
        """Log-likelihood (temperature 1) of each row's actual next step.
        step: (n, 5) rows of [dx, dy, pen_down, pen_up, end] in model units."""
        z = (self.out_w_t @ h.T).T + self.out_b
        pen_logits, rest = z[:, :3], z[:, 3:]
        pi, mu_x, mu_y, s_x, s_y, corr = np.split(rest, 6, axis=1)
        log_pi = pi - pi.max(axis=1, keepdims=True)
        log_pi -= np.log(np.exp(log_pi).sum(axis=1, keepdims=True))
        sx, sy = np.exp(np.clip(s_x, -10, 10)), np.exp(np.clip(s_y, -10, 10))
        rho = np.clip(np.tanh(corr), -0.999, 0.999)
        zx = (step[:, :1] - mu_x) / sx
        zy = (step[:, 1:2] - mu_y) / sy
        one_minus = 1 - rho ** 2
        log_n = (-(zx ** 2 + zy ** 2 - 2 * rho * zx * zy) / (2 * one_minus)
                 - np.log(2 * np.pi * sx * sy * np.sqrt(one_minus)))
        a = log_pi + log_n
        m = a.max(axis=1, keepdims=True)
        log_xy = (m + np.log(np.exp(a - m).sum(axis=1, keepdims=True)))[:, 0]
        log_pen = pen_logits - pen_logits.max(axis=1, keepdims=True)
        log_pen -= np.log(np.exp(log_pen).sum(axis=1, keepdims=True))
        return log_xy + log_pen[np.arange(len(step)), step[:, 2:].argmax(axis=1)]

    def _teacher_force(self, c: np.ndarray, h: np.ndarray, seqs: list[list[list[float]]],
                       score: bool, z: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Feed each row its own step sequence (data units), all rows in one batch.
        Returns final (c, h) and, if `score`, each row's total negative log-likelihood."""
        n, longest = len(seqs), max((len(q) for q in seqs), default=0)
        steps = np.zeros((n, max(longest, 1), 5), np.float32)
        for r, q in enumerate(seqs):
            if q:
                steps[r, :len(q)] = q
        steps[:, :, :2] /= self.scale_factor
        lengths = np.array([len(q) for q in seqs])
        nll = np.zeros(n)
        for t in range(longest):
            live = lengths > t
            if score:
                nll[live] -= self._log_prob(h[live], steps[live, t])
            c[live], h[live] = self._lstm(steps[live, t], c[live], h[live], None if z is None else z[live])
        return c, h, nll

    # --- drawing -----------------------------------------------------------------

    def prime(self, lines: list[Polyline] | None, hold_last: bool = False,
              z: np.ndarray | None = None) -> "Cursor":
        """Have the model read existing polylines (data units, absolute) as if it
        had drawn them itself. The first point of the first line is the origin.

        With `hold_last`, the pen stays down at the end of the last line, so the
        next thing the model draws extends that line instead of starting a new one.
        A VAE decoder is guided by latent vector `z` (zeros if not given)."""
        z = self._z(z) if self.vae is not None else None
        state = self._start(z)
        if not lines:
            return Cursor(state, 0.0, 0.0, pen_down=True, z=z)
        ox, oy = lines[0][0]
        px, py = ox, oy
        for i, line in enumerate(lines):
            for j, (lx, ly) in enumerate(line):
                if i == 0 and j == 0:
                    continue  # the origin itself isn't a step
                lift = j == len(line) - 1 and not (hold_last and i == len(lines) - 1)
                state = self.update([lx - px, ly - py, 0 if lift else 1, 1 if lift else 0, 0], state, z)
                px, py = lx, ly
        return Cursor(state, px - ox, py - oy, pen_down=hold_last, z=z)

    def prime_batch(self, drawings: list[list[Polyline]], hold_last: bool = False,
                    z: Sequence[np.ndarray] | None = None) -> list["Cursor"]:
        """`prime` several drawings at once (one LSTM step per point for all of them).
        A VAE decoder takes one latent vector per drawing in `z`."""
        n = len(drawings)
        zs = np.stack([self._z(None if z is None else z[i]) for i in range(n)]) if self.vae is not None else None
        starts = [self._start(None if zs is None else zs[i]) for i in range(n)]
        c = np.stack([st[0] for st in starts])
        h = np.stack([st[1] for st in starts])
        seqs = [_to_steps(lines, lines[0][0], hold_last) for lines in drawings]
        c, h, _ = self._teacher_force(c, h, seqs, score=False, z=zs)
        cursors = []
        for r, lines in enumerate(drawings):
            (ox, oy), (ex, ey) = lines[0][0], lines[-1][-1]
            cursors.append(Cursor((c[r], h[r]), ex - ox, ey - oy, pen_down=hold_last,
                                  z=None if zs is None else zs[r]))
        return cursors

    def surprise_batch(self, cursor: "Cursor", additions: list[list[Polyline]]) -> np.ndarray:
        """How surprising each set of new strokes is to this model, after it has read
        the drawing in `cursor`: mean negative log-likelihood per pen move (higher =
        more unexpected). `additions` are polylines relative to the cursor's origin."""
        n = len(additions)
        seqs = [_to_steps(lines, (cursor.x, cursor.y), False) for lines in additions]
        zs = None if cursor.z is None else np.repeat(cursor.z[None], n, 0)
        _, _, nll = self._teacher_force(np.repeat(cursor.state[0][None], n, 0),
                                        np.repeat(cursor.state[1][None], n, 0), seqs, score=True, z=zs)
        return nll / np.maximum([len(q) for q in seqs], 1)

    def generate_batch(self, cursor: "Cursor | Sequence[Cursor]", temperatures: Sequence[float],
                       rng: np.random.Generator, max_steps: int | None = None, stop_at_lift: bool = False,
                       min_length: float = 0.0,
                       stop_length: float | Sequence[float] | None = None) -> list[Sketch]:
        """Sample one drawing per temperature as one batch, all continuing from `cursor`
        (or row i from cursor[i]).

        Returned strokes are relative to the origin (see `prime`).
        - stop_at_lift: stop a drawing the first time its pen lifts.
        - min_length (data units): the pen can't lift until it has drawn that far.
        - stop_length (data units, one value or one per row): stop a drawing once it
          has drawn that much ink.
        """
        n = len(temperatures)
        cursors = [cursor] * n if isinstance(cursor, Cursor) else list(cursor)
        ids = np.arange(n)  # which sketch each active row belongs to
        temps = np.asarray(temperatures, np.float64)
        c = np.stack([q.state[0] for q in cursors])
        h = np.stack([q.state[1] for q in cursors])
        x, y = np.array([q.x for q in cursors], float), np.array([q.y for q in cursors], float)
        pen_down = np.array([q.pen_down for q in cursors])
        zs = np.stack([q.z for q in cursors]) if self.vae is not None else None
        drawn = np.zeros(n)
        limits = (np.full(n, np.inf) if stop_length is None
                  else np.broadcast_to(np.asarray(stop_length, float), (n,)).copy())
        strokes: list[list[Polyline]] = [[] for _ in range(n)]
        current: list[Polyline | None] = [None] * n
        finished = [False] * n

        def close(i: int) -> None:
            if current[i] is not None and len(current[i]) > 1:
                strokes[i].append(current[i])
            current[i] = None

        for _ in range(max_steps or self.max_seq_len):
            if not ids.size:
                break
            dx, dy, pen = self._sample_batch(h, temps, rng)
            pen[pen_down & (drawn < min_length)] = 0  # keep the pen down until min_length
            px_dx, px_dy = dx * self.scale_factor, dy * self.scale_factor
            keep = np.ones(ids.size, bool)
            for r, i in enumerate(ids):
                if pen[r] == 2:  # the model chose to end the drawing
                    close(i)
                    finished[i], keep[r] = True, False
                    continue
                nx, ny = x[r] + px_dx[r], y[r] + px_dy[r]
                if pen_down[r]:
                    if current[i] is None:
                        current[i] = [(float(x[r]), float(y[r]))]
                    current[i].append((float(nx), float(ny)))
                    drawn[r] += float(np.hypot(px_dx[r], px_dy[r]))
                if pen[r] == 1 and current[i] is not None:  # pen lifts after this point
                    close(i)
                    if stop_at_lift:
                        finished[i], keep[r] = True, False
                if drawn[r] >= limits[i]:
                    close(i)
                    finished[i], keep[r] = True, False
                x[r], y[r] = nx, ny
            pen_down = pen == 0
            step = np.zeros((ids.size, 5), np.float32)
            step[:, 0], step[:, 1] = dx, dy
            step[np.arange(ids.size), 2 + pen] = 1.0
            # Only advance the drawings that are still going.
            ids, temps, x, y, pen_down, drawn = (a[keep] for a in (ids, temps, x, y, pen_down, drawn))
            if zs is not None:
                zs = zs[keep]
            if ids.size:
                c, h = self._lstm(step[keep], c[keep], h[keep], zs)
        for i in ids:
            close(i)
        return [Sketch(strokes[i], finished[i]) for i in range(n)]

    def generate(self, cursor: "Cursor", temperature: float, rng: np.random.Generator,
                 max_steps: int | None = None, stop_at_lift: bool = False,
                 min_length: float = 0.0) -> Sketch:
        """Sample a single drawing (see `generate_batch`)."""
        return self.generate_batch(cursor, [temperature], rng, max_steps, stop_at_lift, min_length)[0]

    def draw(self, prime: list[Polyline] | None, temperature: float, rng: np.random.Generator,
             max_steps: int | None = None) -> Sketch:
        """Generate a sketch, optionally after reading `prime` (see `prime`)."""
        return self.generate(self.prime(prime), temperature, rng, max_steps)


def _lstm_cell(kernel_t: np.ndarray, bias: np.ndarray, x: np.ndarray, c: np.ndarray,
               h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TF BasicLSTMCell step (gates i, j, f, o; forget bias 1.0) with a transposed kernel."""
    z = (kernel_t @ np.concatenate([x, h], axis=1).T).T + bias
    i, j, f, o = np.split(z, 4, axis=1)
    c = c * _sigmoid(f + 1.0) + _sigmoid(i) * np.tanh(j)
    return c, np.tanh(c) * _sigmoid(o)


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Spherical interpolation between latent vectors (t=0: a, t=1: b). The sketch-rnn-js
    README suggests it over the interpolation demo's linear mix for Gaussian latents."""
    na, nb = a / np.linalg.norm(a), b / np.linalg.norm(b)
    omega = np.arccos(np.clip(np.dot(na, nb), -1.0, 1.0))
    if omega < 1e-6:
        return (1 - t) * a + t * b
    return ((np.sin((1 - t) * omega) * a + np.sin(t * omega) * b) / np.sin(omega)).astype(np.float32)


def _to_steps(lines: list[Polyline], start: tuple[float, float], hold_last: bool) -> list[list[float]]:
    """Polylines -> stroke-5 steps [dx, dy, down, up, end] (data units), moving from `start`.
    Each point's pen state says whether the pen stays down after it (as in `prime`)."""
    steps = []
    px, py = start
    for i, line in enumerate(lines):
        for j, (lx, ly) in enumerate(line):
            if not steps and (lx, ly) == (px, py):
                continue  # already there: the origin itself isn't a step
            lift = j == len(line) - 1 and not (hold_last and i == len(lines) - 1)
            steps.append([lx - px, ly - py, 0.0 if lift else 1.0, 1.0 if lift else 0.0, 0.0])
            px, py = lx, ly
    return steps


@dataclass(frozen=True)
class Cursor:
    """The model's memory and pen position after reading part of a drawing."""

    state: tuple[np.ndarray, np.ndarray]
    x: float
    y: float
    pen_down: bool
    z: np.ndarray | None = None  # VAE models: the latent vector guiding the decoder


class Guided:
    """A VAE model with a fixed latent vector, usable anywhere a decoder-only model is:
    it has the same prime/generate/surprise methods, all guided by `z`."""

    def __init__(self, model: SketchRNN, z: np.ndarray, label: str = "vae"):
        self.model, self.z = model, np.asarray(z, np.float32)
        self.name = f"{model.name}:{label}"
        self.scale_factor, self.max_seq_len = model.scale_factor, model.max_seq_len

    def prime(self, lines: list[Polyline] | None, hold_last: bool = False) -> Cursor:
        return self.model.prime(lines, hold_last, self.z)

    def prime_batch(self, drawings: list[list[Polyline]], hold_last: bool = False) -> list[Cursor]:
        return self.model.prime_batch(drawings, hold_last, [self.z] * len(drawings))

    def generate_batch(self, *args, **kwargs) -> list[Sketch]:
        return self.model.generate_batch(*args, **kwargs)

    def generate(self, *args, **kwargs) -> Sketch:
        return self.model.generate(*args, **kwargs)

    def surprise_batch(self, cursor: Cursor, additions: list[list[Polyline]]) -> np.ndarray:
        return self.model.surprise_batch(cursor, additions)

    def draw(self, prime: list[Polyline] | None, temperature: float, rng: np.random.Generator,
             max_steps: int | None = None) -> Sketch:
        return self.model.generate(self.prime(prime), temperature, rng, max_steps)


_typical_size: dict[str, float] = {}


def typical_size(model: SketchRNN, rng: np.random.Generator) -> float:
    """Median size (data units) of the drawings this model makes on its own."""
    if model.name not in _typical_size:
        sizes = []
        for sk in model.generate_batch(model.prime(None), [0.25] * 3, rng):
            if sk.strokes:
                xs = [p[0] for s in sk.strokes for p in s]
                ys = [p[1] for s in sk.strokes for p in s]
                sizes.append(max(max(xs) - min(xs), max(ys) - min(ys)))
        _typical_size[model.name] = float(np.median(sizes)) if sizes else 900.0
    return _typical_size[model.name]


def canvas_scale(model: SketchRNN, user_size: float, canvas_size: float, rng: np.random.Generator,
                 progress: float = 0.7) -> float:
    """Canvas px per data unit, chosen so a human drawing `user_size` px across reads
    as `progress` of a full drawing, while a full drawing still fits on the canvas."""
    full = typical_size(model, rng)
    return min(max(user_size, 40.0) / (progress * full), 0.95 * canvas_size / full)


# --- loading -------------------------------------------------------------------

_models: OrderedDict[str, SketchRNN] = OrderedDict()
_lock = threading.Lock()


def _download(name: str, kind: str, path: str) -> None:
    url = MODEL_URL.format(size=MODEL_SIZE, name=name, kind=kind)
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = resp.read()
    tmp = f"{path}.{os.getpid()}.part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def load(name: str, kind: str = "gen") -> SketchRNN:
    """Load a pretrained model by Quick Draw category (underscored, e.g. "fire_hydrant"):
    kind "gen" (decoder only) or "vae" (with encoder). Downloads once to a temp-dir
    cache, keeps a few in memory."""
    key = f"{name}.{kind}"
    with _lock:
        if key in _models:
            _models.move_to_end(key)
            return _models[key]

    os.makedirs(CACHE_DIR, exist_ok=True)
    # Decoder-only caches keep their original names, so existing downloads are reused.
    base = os.path.join(CACHE_DIR, f"{MODEL_SIZE}-{name}" + ("" if kind == "gen" else f".{kind}"))
    try:
        with np.load(base + ".npz") as z:
            model = SketchRNN.from_arrays(json.loads(str(z["info"])), z)
    except (OSError, KeyError, ValueError):
        source = os.path.join(CACHE_DIR, f"{MODEL_SIZE}-{name}.{kind}.json")
        if not os.path.exists(source):
            _download(name, kind, source)
        with open(source, encoding="utf-8") as f:
            model = SketchRNN.from_spec(json.load(f))
        # Save the decoded weights: np.load is ~20x faster than parsing the JSON again.
        tmp = f"{base}.{os.getpid()}.part.npz"
        np.savez(tmp, info=json.dumps(model.info), **model.arrays())
        os.replace(tmp, base + ".npz")

    with _lock:
        _models[key] = model
        while len(_models) > MAX_MODELS_IN_MEMORY:
            _models.popitem(last=False)
    return model

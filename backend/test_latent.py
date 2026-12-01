"""Tests for SketchRNN's VAE path (encoder, latent-guided decoder, slerp) and latent.py.

Uses a tiny model with random weights, so no network or downloads are needed.
"""

import random
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from drawing_models import DrawingContext, latent, sketch_rnn, strokes_from_actions
from drawing_models.sketch_rnn import Guided, SketchRNN, slerp

ENC, Z, DEC = 4, 3, 8


def tiny_vae(seed=0):
    r = np.random.default_rng(seed)
    w = lambda *shape: r.normal(0, 0.5, shape).astype(np.float32)  # noqa: E731
    vae = {
        "fw_t": w(4 * ENC, 5 + ENC), "fw_b": w(4 * ENC), "bw_t": w(4 * ENC, 5 + ENC), "bw_b": w(4 * ENC),
        "mu_w": w(2 * ENC, Z), "mu_b": w(Z), "sigma_w": w(2 * ENC, Z), "sigma_b": w(Z),
        "init_w": w(Z, 2 * DEC), "init_b": w(2 * DEC),
    }
    info = {"name": "tiny", "scale_factor": 50.0, "max_seq_len": 30, "mode": 1}
    return SketchRNN(info, w(DEC, 123), w(123), w(5 + Z + DEC, 4 * DEC), np.zeros(4 * DEC, np.float32), vae)


LINES = [[(0.0, 0.0), (60.0, 10.0), (90.0, 70.0)], [(100.0, 20.0), (150.0, 40.0)]]


class VaeTests(unittest.TestCase):
    def test_encode_is_deterministic_and_latent_sized(self):
        vae = tiny_vae()
        mu, sigma = vae.encode(LINES)
        self.assertEqual(mu.shape, (Z,))
        self.assertTrue(np.all(sigma > 0))
        self.assertTrue(np.allclose(mu, vae.encode(LINES)[0]))
        self.assertFalse(np.allclose(mu, vae.encode(LINES[:1])[0]))

    def test_latent_vector_guides_the_decoder(self):
        vae = tiny_vae()
        a, b = vae.prime(LINES, z=np.zeros(Z)), vae.prime(LINES, z=np.ones(Z))
        self.assertFalse(np.allclose(a.state[1], b.state[1]))
        self.assertTrue(np.allclose(a.z, 0))

    def test_prime_batch_matches_prime_per_latent(self):
        vae = tiny_vae()
        zs = [np.zeros(Z), np.full(Z, 0.5)]
        batch = vae.prime_batch([LINES, LINES], hold_last=True, z=zs)
        for z, cursor in zip(zs, batch):
            single = vae.prime(LINES, hold_last=True, z=z)
            self.assertTrue(np.allclose(single.state[1], cursor.state[1], atol=1e-5))
            self.assertEqual((single.x, single.y, single.pen_down), (cursor.x, cursor.y, cursor.pen_down))

    def test_guided_model_draws_within_ink_limit(self):
        guided = Guided(tiny_vae(), np.full(Z, 0.3))
        for sk in guided.generate_batch(guided.prime(LINES), [0.5] * 4, np.random.default_rng(0), stop_length=80):
            drawn = sum(np.hypot(*np.diff(np.array(s), axis=0).T).sum() for s in sk.strokes)
            self.assertLess(drawn, 80 + 50 * 6)  # stops within one (large, random-weight) step
        self.assertEqual(guided.name, "tiny:vae")
        self.assertEqual(guided.surprise_batch(guided.prime(LINES), [[[(1.0, 1.0), (5.0, 5.0)]]]).shape, (1,))

    def test_decoder_only_models_refuse_to_encode(self):
        gen = SketchRNN({"name": "g", "scale_factor": 50.0, "max_seq_len": 30, "mode": 2},
                        np.zeros((8, 123), np.float32), np.zeros(123, np.float32),
                        np.zeros((13, 32), np.float32), np.zeros(32, np.float32))
        with self.assertRaises(ValueError):
            gen.encode(LINES)


class SlerpTests(unittest.TestCase):
    def test_endpoints_and_norm(self):
        a, b = np.array([1.0, 0.0, 0.0]), np.array([0.0, 2.0, 0.0])
        self.assertTrue(np.allclose(slerp(a, b, 0), a))
        self.assertTrue(np.allclose(slerp(a, b, 1), b))
        mid = slerp(a, b, 0.5)
        self.assertGreater(np.linalg.norm(mid), np.linalg.norm((a + b) / 2))  # doesn't shrink like linear mixing


class LatentModuleTests(unittest.TestCase):
    def ctx(self, variation):
        strokes = strokes_from_actions([{"tool": "brush", "points": [{"x": 300 + i * 10, "y": 300 + (i % 3) * 8}
                                                                      for i in range(20)]}])
        return DrawingContext.build(Image.new("RGB", (800, 600), "white"), strokes, "tiny",
                                    rng=random.Random(0), variation=variation, strength=0.2)

    def test_latent_mode_guides_by_the_drawings_encoding(self):
        vae = tiny_vae()
        with patch.object(sketch_rnn, "load", lambda name, kind="gen": vae):
            ctx = self.ctx("latent")
            model, k = latent.drawing_model(ctx, np.random.default_rng(0))
            self.assertIsInstance(model, Guided)
            mu = latent.encoding(ctx, "tiny", k)
            self.assertTrue(np.allclose(latent.latent_vector(ctx, "tiny", k, 0.0, None), mu))
            varied = latent.latent_vector(ctx, "tiny", k, 0.3, np.random.default_rng(1))
            self.assertFalse(np.allclose(varied, mu))

    def test_handoff_mode_uses_decoder_only_models(self):
        gen = tiny_vae()  # stands in for the decoder-only model; only identity matters
        with patch.object(sketch_rnn, "load", lambda name, kind="gen": gen if kind == "gen" else None):
            model, _ = latent.drawing_model(self.ctx("handoff"), np.random.default_rng(0))
        self.assertIs(model, gen)


if __name__ == "__main__":
    unittest.main()

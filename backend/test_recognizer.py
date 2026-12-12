"""Tests for drawing recognition and how it picks the AI's subjects (no network needed)."""

import random
import unittest
from collections import Counter

import numpy as np

import ai_model
from drawing_models import recognizer, strokes_from_actions
from drawing_models.subjects import SUBJECTS


class RecognizerTests(unittest.TestCase):
    def test_subject_is_a_plausible_guess_with_flattened_odds(self):
        guesses = [("cat", 0.64), ("owl", 0.16), ("bee", 0.001)]
        rng = random.Random(0)
        counts = Counter(recognizer.choose_subject(guesses, rng) for _ in range(4000))
        self.assertEqual(set(counts), {"cat", "owl"})  # bee is below MIN_PROBABILITY
        # Plain probability would pick owl 20% of the time; flattened, sqrt(.16)/(sqrt(.64)+sqrt(.16)) = 1/3.
        self.assertAlmostEqual(counts["owl"] / 4000, 1 / 3, delta=0.03)
        # Only the top guess is plausible: always draw it.
        self.assertEqual({recognizer.choose_subject([("flower", 0.99), ("bee", 0.001)], rng) for _ in range(50)},
                         {"flower"})

    def test_reinterpretation_is_never_the_top_guess(self):
        guesses = [("cat", 0.6), ("tiger", 0.32), ("owl", 0.08), ("bee", 0.001)]
        rng = random.Random(0)
        counts = Counter(recognizer.choose_reinterpretation(guesses, rng) for _ in range(4000))
        self.assertEqual(set(counts), {"tiger", "owl"})  # bee is below MIN_PROBABILITY
        # Flattened: sqrt(.08) / (sqrt(.32) + sqrt(.08)) = 1/3 (plain probability: 20%).
        self.assertAlmostEqual(counts["owl"] / 4000, 1 / 3, delta=0.03)
        # No plausible runner-up: still the runner-up, so the duel has two topics.
        self.assertEqual(recognizer.choose_reinterpretation([("flower", 0.99), ("bee", 0.001)], rng), "bee")
        self.assertIsNone(recognizer.choose_reinterpretation([("flower", 1.0)], rng))

    def test_drawing_is_centered_and_fits_like_quick_draw(self):
        image = recognizer.rasterize([[(100, 100), (500, 100)], [(100, 300), (500, 300)]])
        self.assertEqual(image.shape, (28, 28))
        cols = np.nonzero(image.max(axis=0) > 0.1)[0]
        self.assertGreaterEqual(cols.min(), 0)
        self.assertLessEqual(cols.max(), 27)
        self.assertAlmostEqual((cols.min() + cols.max()) / 2, 13.5, delta=1.0)

    def test_blank_drawing(self):
        self.assertEqual(recognizer.rasterize([]).max(), 0)


@unittest.skipUnless(recognizer.available(), "recognizer.npz not trained yet")
class PlanSubjectsTests(unittest.TestCase):
    def setUp(self):
        self.strokes = strokes_from_actions([{"tool": "brush", "points": [
            {"x": 300 + 100 * np.cos(t), "y": 300 + 100 * np.sin(t)} for t in np.linspace(0, 6.3, 40)]}])

    def test_top_guess_first_then_other_guesses_then_random(self):
        report = {"timings": {}}
        order, recognized = ai_model.plan_subjects(self.strokes, 7, random.Random(0), True, report)
        guesses = [g["subject"] for g in report["recognition"]["guesses"]]
        self.assertTrue(recognized)
        self.assertEqual(order[:len(guesses)], guesses)
        self.assertEqual(len(set(order)), 7)
        self.assertIn("recognize", report["timings"])

    def test_random_when_recognition_is_off_or_canvas_blank(self):
        for strokes, recognize in ((self.strokes, False), ([], True)):
            report = {"timings": {}}
            order, recognized = ai_model.plan_subjects(strokes, 3, random.Random(0), recognize, report)
            self.assertEqual(len(order), 3)
            self.assertTrue(set(order) <= set(SUBJECTS))
            self.assertFalse(recognized)
            self.assertNotIn("recognition", report)


if __name__ == "__main__":
    unittest.main()

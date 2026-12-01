"""Tests for drawing recognition and how it picks the AI's subjects (no network needed)."""

import random
import unittest
from collections import Counter

import numpy as np

import ai_model
from drawing_models import recognizer, strokes_from_actions
from drawing_models.subjects import SUBJECTS

GUESSES = [("cat", 0.6), ("tiger", 0.2), ("lion", 0.1), ("dog", 0.05), ("owl", 0.03), ("bee", 0.01)]


class ChooseAlternatesTests(unittest.TestCase):
    def test_alternates_are_other_plausible_readings(self):
        picked = recognizer.choose_alternates(GUESSES, 3, random.Random(0))
        self.assertEqual(len(set(picked)), 3)
        self.assertNotIn("cat", picked)  # the top guess is the main subject, not an alternate
        self.assertTrue(set(picked) <= {"tiger", "lion", "dog", "owl"})  # "bee" is under 2%

    def test_likelier_readings_are_picked_more_often(self):
        firsts = Counter(recognizer.choose_alternates(GUESSES, 1, random.Random(i))[0] for i in range(4000))
        self.assertGreater(firsts["tiger"], firsts["lion"])
        self.assertGreater(firsts["lion"], firsts["dog"])

    def test_confident_recognition_still_gets_one_alternate(self):
        confident = [("cat", 0.97), ("dog", 0.01), ("owl", 0.01)]
        self.assertEqual(recognizer.choose_alternates(confident, 3, random.Random(0)), ["dog"])


class RasterizeTests(unittest.TestCase):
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
        order, alternates, recognized = ai_model.plan_subjects(self.strokes, 7, random.Random(0), True, report)
        guesses = [g["subject"] for g in report["recognition"]["guesses"]]
        self.assertTrue(recognized)
        self.assertEqual(order[:len(guesses)], guesses)
        self.assertEqual(len(set(order)), 7)
        self.assertTrue(alternates and set(alternates) <= set(guesses[1:]))
        self.assertIn("recognize", report["timings"])

    def test_random_when_recognition_is_off_or_canvas_blank(self):
        for strokes, recognize in ((self.strokes, False), ([], True)):
            report = {"timings": {}}
            order, alternates, recognized = ai_model.plan_subjects(strokes, 3, random.Random(0), recognize, report)
            self.assertEqual(len(order), 3)
            self.assertTrue(set(order) <= set(SUBJECTS))
            self.assertEqual((alternates, recognized), ([], False))
            self.assertNotIn("recognition", report)


if __name__ == "__main__":
    unittest.main()

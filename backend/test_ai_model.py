"""Tests for the two-choice, limited-ink turn logic."""

import random
import threading
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

import ai_model
from ai_model import INK_LIMIT, RAW_CANDIDATES, generate_drawing, trim_strokes
from drawing_models import MODELS, recognizer
from drawing_models.strokes import Stroke


class AITurnTests(unittest.TestCase):
    def test_trim_strokes_keeps_only_first_budget_of_path(self):
        strokes = [
            Stroke(points=[(0, 0), (200, 0)]),
            Stroke(points=[(0, 10), (200, 10)]),
            Stroke(points=[(0, 20), (100, 20)]),
        ]
        limited = trim_strokes(strokes)
        self.assertEqual(len(limited), 2)
        self.assertEqual(limited[1].points[-1], (100, 10))
        self.assertEqual(sum(stroke.length for stroke in limited), INK_LIMIT)

    def test_candidates_use_distinct_subjects_and_selected_mode(self):
        seen = []

        def draw(ctx):
            seen.append(ctx.subject)
            return [Stroke(points=[(0, 0), (400, 0)])], "generated"

        image = Image.new("RGB", (800, 600), "white")
        with patch.dict(MODELS, {"continue": draw}):
            candidates = generate_drawing(image, [], mode="continue", rng=random.Random(1))
        self.assertEqual(len(candidates), 2)
        self.assertEqual(len(seen), RAW_CANDIDATES)
        self.assertEqual(len(set(seen)), RAW_CANDIDATES)
        chosen = [candidate[3] for candidate in candidates]
        self.assertEqual(len(set(chosen)), 2)
        self.assertTrue(set(chosen) <= set(seen))
        self.assertTrue(all(candidate[2][0]["points"][-1]["x"] == 300 for candidate in candidates))

    def test_empty_subject_is_retried(self):
        attempts = []

        lock = threading.Lock()  # candidates are drawn in parallel

        def draw(ctx):
            with lock:
                attempts.append(ctx.subject)
                first = len(attempts) == 1
            if first:
                return [], ""
            return [Stroke(points=[(0, 0), (20, 0)])], "generated"

        image = Image.new("RGB", (800, 600), "white")
        with patch.dict(MODELS, {"complete": draw}):
            candidates = generate_drawing(image, [], rng=random.Random(2))
        self.assertEqual(len(attempts), RAW_CANDIDATES + 1)
        self.assertEqual(len(candidates), 2)
        self.assertNotIn(attempts[0], [candidate[3] for candidate in candidates])

    def test_accepted_strokes_are_used_as_model_context(self):
        counts = []

        def draw(ctx):
            counts.append(len(ctx.strokes))
            return [Stroke(points=[(0, 0), (20, 0)])], "generated"

        image = Image.new("RGB", (800, 600), "white")
        prior = {"tool": "brush", "points": [{"x": 0, "y": 0}, {"x": 20, "y": 0}]}
        current = {"tool": "brush", "points": [{"x": 0, "y": 10}, {"x": 20, "y": 10}]}
        with patch.dict(MODELS, {"complete": draw}):
            generate_drawing(image, [current], context_actions=[prior, current],
                             rng=random.Random(3))
        self.assertEqual(counts, [2] * RAW_CANDIDATES)

    def test_keeps_the_two_most_visually_different_candidates(self):
        # Candidates draw a horizontal line at different heights, except one vertical line.
        lock = threading.Lock()  # candidates are drawn in parallel

        def draw(ctx):
            with lock:
                draw.n += 1
                n = draw.n
            if n == 4:
                return [Stroke(points=[(400, 100), (400, 400)])], "generated"
            y = 100 + 5 * n
            return [Stroke(points=[(100, y), (400, y)])], "generated"
        draw.n = 0

        report = {}
        image = Image.new("RGB", (800, 600), "white")
        with (patch.dict(MODELS, {"complete": draw}),
              patch.object(recognizer, "available", lambda: False)):  # no builds-toward filter
            candidates = generate_drawing(image, [], rng=random.Random(5), report=report)
        xs = [{p["x"] for p in c[2][0]["points"]} for c in candidates]
        self.assertIn({400}, xs)  # the odd one out is always one of the two
        self.assertEqual(report["variety"]["candidates"], RAW_CANDIDATES)
        self.assertGreaterEqual(report["variety"]["distance"], report["variety"]["averageDistance"])

    def test_recognized_duel_offers_two_topics_obvious_and_reinterpretation(self):
        guesses = [("cat", 0.6), ("tiger", 0.3), ("owl", 0.1)]

        def draw(ctx):
            y = {"cat": 100, "tiger": 300, "owl": 500}[ctx.subject]
            return [Stroke(points=[(100, y), (400, y)])], "generated"

        image = Image.new("RGB", (800, 600), "white")
        stroke = {"tool": "brush", "points": [{"x": 300, "y": 300}, {"x": 400, "y": 320}]}
        for seed in range(6):
            report = {"timings": {}}
            with (patch.dict(MODELS, {"complete": draw}),
                  patch.object(recognizer, "available", lambda: True),
                  # The human's drawing alone reads as `guesses`; with AI strokes, as every
                  # subject strongly (so all candidates build toward their subject).
                  patch.object(recognizer, "recognize",
                               lambda strokes: guesses if len(strokes) == 1 else [(s, 0.5) for s, _ in guesses]),
                  patch.object(ai_model, "_preload", lambda *a: None)):
                candidates = generate_drawing(image, [stroke], rng=random.Random(seed), report=report,
                                              scorer=None, variation="handoff")
            readings = report["recognition"]["readings"]
            self.assertEqual(sorted(readings), ["obvious", "reinterpretation"])
            for candidate, reading in zip(candidates, readings):
                self.assertEqual(candidate[3] == "cat", reading == "obvious")

    def test_greedy_also_sometimes_draws_a_less_obvious_reading(self):
        guesses = [("cat", 0.6), ("tiger", 0.3), ("owl", 0.1)]
        seen = set()

        def greedy(ctx):
            ctx.report["chosenSubject"] = ctx.subject
            return [Stroke(points=[(100, 100), (200, 100)])], "drew"

        image = Image.new("RGB", (800, 600), "white")
        stroke = {"tool": "brush", "points": [{"x": 300, "y": 300}, {"x": 400, "y": 320}]}
        for seed in range(12):
            report = {"timings": {}}
            with (patch.dict(MODELS, {"greedy": greedy}),
                  patch.object(recognizer, "available", lambda: True),
                  patch.object(recognizer, "recognize", lambda strokes: guesses)):
                [result] = generate_drawing(image, [stroke], mode="greedy", rng=random.Random(seed),
                                            report=report, scorer=None)
            reading = report["recognition"]["reading"]
            self.assertEqual(reading == "obvious", result[3] == "cat")
            seen.add(reading)
        self.assertEqual(seen, {"obvious", "reinterpretation"})

    def test_builds_toward_keeps_the_better_half_that_reads_as_its_subject(self):
        self.assertEqual(ai_model._builds_toward([0.1, 0.9, 0.5, 0.3]), [False, True, True, False])
        self.assertEqual(ai_model._builds_toward([0.9, 0.1, 0.5]), [True, False, True])  # half of 3 rounds up
        # Too few read as their subject: still offer the two that read best.
        self.assertEqual(ai_model._builds_toward([0.9, 0.15, 0.04, 0.01]), [True, True, False, False])

    def test_builds_toward_judges_each_subject_on_its_own(self):
        scores = [0.9, 0.1, 0.5, 0.15, 0.04, 0.01]
        subjects = ["cat", "cat", "cat", "pig", "pig", "pig"]
        # cat: top half (2 of 3). pig: none reach MIN_READS, but its best stays so the
        # pair can still be two different subjects.
        self.assertEqual(ai_model._builds_toward(scores, subjects), [True, False, True, True, False, False])

    def test_variety_pick_prefers_two_different_subjects(self):
        images = [Image.new("RGB", (64, 64), "white") for _ in range(3)]
        draw = [ImageDraw.Draw(im) for im in images]
        draw[0].line([(0, 32), (64, 32)], fill="black", width=3)
        draw[1].line([(32, 0), (32, 64)], fill="black", width=3)
        draw[2].line([(0, 30), (64, 34)], fill="black", width=3)
        # 0 and 1 are the most different, but they're both cats.
        (i, j), _, _ = ai_model._most_different_pair(images, ["cat", "cat", "pig"])
        self.assertIn(2, (i, j))

    def test_variety_pick_only_pairs_candidates_that_build_toward_their_subject(self):
        # 0 and 1 are the most different pair, but 1 doesn't build toward its subject.
        images = [Image.new("RGB", (64, 64), "white") for _ in range(3)]
        draw = [ImageDraw.Draw(im) for im in images]
        draw[0].line([(0, 32), (64, 32)], fill="black", width=3)
        draw[1].line([(32, 0), (32, 64)], fill="black", width=3)
        draw[2].line([(0, 30), (64, 34)], fill="black", width=3)
        (i, j), _, _ = ai_model._most_different_pair(images)
        self.assertEqual({i, j}, {0, 1})
        (i, j), _, _ = ai_model._most_different_pair(images, allowed=[True, False, True])
        self.assertEqual({i, j}, {0, 2})

    def test_failed_subjects_are_not_exposed_in_error(self):
        image = Image.new("RGB", (800, 600), "white")
        with patch.dict(MODELS, {"complete": lambda ctx: ([], "")}):
            with self.assertRaisesRegex(RuntimeError, "couldn't make two choices") as raised:
                generate_drawing(image, [], rng=random.Random(4))
        self.assertEqual(str(raised.exception), "The AI couldn't make two choices this turn")


if __name__ == "__main__":
    unittest.main()

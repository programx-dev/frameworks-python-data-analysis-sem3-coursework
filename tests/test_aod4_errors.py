"""Проверки подсчёта ошибок по заданным рамкам, без весов детектора."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts.aod4_errors import Box, analyze, match, parse_box, read_predictions


class DetectorErrors(unittest.TestCase):
    def setUp(self):
        self.bird = Box(0, 0.25, 0.25, 0.1, 0.1)
        self.drone = Box(1, 0.75, 0.75, 0.04, 0.04)
        self.truth = {"a": [self.bird], "b": [self.drone]}

    def test_correct_labels_and_duplicate(self):
        result = analyze(self.truth, {"a": [self.bird, self.bird], "b": [self.drone]}, 0.5)
        bird, drone = result["metrics"]
        self.assertEqual((bird["TP"], bird["FP"], bird["FN"]), (1, 1, 0))
        self.assertAlmostEqual(bird["F1"], 2 / 3)
        self.assertEqual(drone["F1"], 1)
        self.assertEqual(result["confusion"][2]["Bird"], 1)

    def test_wrong_class_and_no_predictions(self):
        wrong = Box(1, 0.25, 0.25, 0.1, 0.1)
        result = analyze(self.truth, {"a": [wrong], "b": []}, 0.5)
        bird, drone = result["metrics"]
        self.assertEqual((bird["FN"], drone["FP"], drone["FN"]), (1, 1, 1))
        self.assertIsNone(bird["precision"])
        self.assertEqual(result["confusion"][0]["Drone"], 1)
        self.assertEqual(result["confusion"][1]["Background"], 1)
        self.assertEqual(sum(r["FN"] for r in result["recall_by_size"]), 2)

    def test_true_match_has_priority_over_wrong_class(self):
        wrong = Box(1, 0.25, 0.25, 0.1, 0.1, 0.9)
        right = Box(0, 0.25, 0.25, 0.1, 0.1, 0.6)
        rows = list(match([self.bird], [wrong, right], 0.5))
        self.assertEqual([r[0] for r in rows], ["TP", "FP"])

    def test_iou_boundary_and_area_bins(self):
        half = Box(0, 0.25, 0.25, 0.05, 0.1)
        self.assertAlmostEqual(half.iou(self.bird), 0.5)
        self.assertEqual(next(match([self.bird], [half], 0.5))[0], "TP")
        self.assertEqual([r[0] for r in match([self.bird], [half], 0.51)], ["FN", "FP"])
        small = Box(0, 0.25, 0.25, 0.05, 0.05)
        self.assertEqual([b.size for b in (self.drone, small, self.bird)], ["<0.25%", "0.25–1%", "≥1%"])
        with self.assertRaises(ValueError):
            parse_box([0, 0, 0, 1, 1], "a")

    def test_predictions_require_all_frames_and_filter_scores(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.json"
            args = SimpleNamespace(predictions=path, conf=0.1)
            raw = {"frames": {"a": [[0, 0.25, 0.25, 0.1, 0.1, 0.09]]}}
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_predictions(args, self.truth)
            raw["frames"]["b"] = []
            path.write_text(json.dumps(raw), encoding="utf-8")
            data, predictions = read_predictions(args, self.truth)
            self.assertEqual(predictions, {"a": [], "b": []})
            data["settings"] = {"min_conf": 0.25}
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_predictions(args, self.truth)

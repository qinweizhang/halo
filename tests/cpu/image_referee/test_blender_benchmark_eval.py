"""Check paired metrics, physical-candidate consistency, and label swapping."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.image_referee.blender.evaluate_benchmark import ordered_candidates, summarize


class BenchmarkMetricsTests(unittest.TestCase):
    def test_swapping_changes_position_not_correct_candidate(self):
        scene = {"candidates": {"a": "a.png", "b": "b.png"}, "correct_candidate": "a"}
        self.assertEqual(ordered_candidates(scene, "orig"), ("a.png", "b.png", "left"))
        self.assertEqual(ordered_candidates(scene, "swapped"), ("b.png", "a.png", "right"))

    def test_position_bias_is_not_consistency(self):
        records = [
            {"scene_id": "one", "order": "orig", "parsed": True, "correct": True, "pred_winner": "left"},
            {"scene_id": "one", "order": "swapped", "parsed": True, "correct": False, "pred_winner": "left"},
        ]
        result = summarize(records)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["complete_scenes"], 1)
        self.assertEqual(result["both_orders_accuracy"], 0)
        self.assertEqual(result["order_consistency"], 0)

    def test_incomplete_pairs_do_not_enter_scene_metrics(self):
        records = [{"scene_id": "one", "order": "orig", "parsed": False, "correct": False, "pred_winner": None}]
        result = summarize(records)
        self.assertEqual(result["accuracy"], 0)
        self.assertIsNone(result["both_orders_accuracy"])
        self.assertIsNone(result["pred_left_rate"])


if __name__ == "__main__":
    unittest.main()

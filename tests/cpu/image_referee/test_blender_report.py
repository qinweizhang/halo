"""Verify report denominators, label integrity, and HTML escaping."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.image_referee.blender.report import (
    generate_report,
    rejection_counts,
    safe_url,
    summarize,
    validated_models,
)


class BlenderReportTests(unittest.TestCase):
    def test_ties_are_not_malformed_json(self):
        counts = rejection_counts(
            [
                {"parsed": False, "raw_text": '```json\n{"winner":"tie"}\n```'},
                {"parsed": False, "raw_text": '{"winner":'},
                {"parsed": True, "raw_text": '{"winner":"left"}'},
            ]
        )
        self.assertEqual(counts, {"ties": 1, "other_nonbinary": 0, "malformed": 1})

    def setUp(self):
        self.scene = {
            "scene_id": "scene_00000",
            "source": "source.png",
            "candidates": {"a": "a.png", "b": "b.png"},
            "correct_candidate": "a",
            "instruction": "Recolor the central object.",
            "scene": {"shape": "bottle"},
            "defect": {"axis": "x", "scale_factor": 0.65, "operation": "compress"},
        }
        self.records = [
            {
                "scene_id": "scene_00000",
                "order": "orig",
                "gold_winner": "left",
                "pred_winner": "left",
                "parsed": True,
                "correct": True,
                "evidence": "Same shape.",
                "raw_text": "{}",
            },
            {
                "scene_id": "scene_00000",
                "order": "swapped",
                "gold_winner": "right",
                "pred_winner": "right",
                "parsed": True,
                "correct": True,
                "evidence": "Same shape.",
                "raw_text": "{}",
            },
        ]
        self.results = {"stage": "Step 1", "models": [{"label": "Base", "records": self.records}]}

    def test_orders_do_not_double_scene_denominator(self):
        measured = summarize(self.records)
        self.assertEqual(measured["judgments"], 2)
        self.assertEqual(measured["complete_scenes"], 1)
        self.assertEqual(measured["both_correct"], 1)
        self.assertEqual(measured["consistent"], 1)

    def test_always_left_is_not_order_consistent(self):
        records = copy.deepcopy(self.records)
        records[1].update(pred_winner="left", correct=False)
        measured = summarize(records)
        self.assertEqual(measured["correct"], 1)
        self.assertEqual(measured["both_correct"], 0)
        self.assertEqual(measured["consistent"], 0)

    def test_unparsed_is_incorrect_and_cannot_be_consistent(self):
        records = copy.deepcopy(self.records)
        records[1].update(pred_winner=None, parsed=False, correct=False)
        measured = summarize(records)
        self.assertEqual(measured["parsed"], 1)
        self.assertEqual(measured["consistent"], 0)
        self.assertEqual(measured["judgments"], 2)

    def test_partial_pair_does_not_count_as_complete(self):
        measured = summarize(self.records[:1])
        self.assertEqual(measured["complete_scenes"], 0)
        self.assertEqual(measured["scenes"], 1)

    def test_bad_labels_duplicate_measurements_and_false_correctness_rejected(self):
        for mutate in (
            lambda records: records[0].update(gold_winner="right"),
            lambda records: records.append(copy.deepcopy(records[0])),
            lambda records: records[0].update(correct=False),
        ):
            with self.subTest(mutate=mutate):
                results = copy.deepcopy(self.results)
                mutate(results["models"][0]["records"])
                with self.assertRaises(ValueError):
                    validated_models(results, {self.scene["scene_id"]: self.scene})

    def test_self_contained_report_escapes_outputs(self):
        results = copy.deepcopy(self.results)
        results["models"][0]["records"][0]["raw_text"] = '</pre><script>alert("bad")</script>'
        results["comparison_notes"] = ["<img src=x onerror=alert(1)>"]
        results["job"] = {"url": "javascript:alert(1)", "id": "test"}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("source.png", "a.png", "b.png"):
                Image.new("RGB", (64, 64), "red").save(root / name)
            report = generate_report(results, [self.scene], root, "<script>title</script>")
        self.assertIn("data:image/jpeg;base64,", report)
        self.assertIn("&lt;script&gt;", report)
        self.assertNotIn('<script>alert("bad")', report)
        self.assertNotIn("javascript:alert", report)
        self.assertNotIn("<img src=x", report)
        self.assertEqual(report.count("<script>"), 1)
        self.assertIn("Both orders correct", report)

    def test_image_traversal_is_rejected(self):
        scene = copy.deepcopy(self.scene)
        scene["source"] = "../outside.png"
        with tempfile.TemporaryDirectory() as temp, self.assertRaises(ValueError):
            generate_report(self.results, [scene], Path(temp), "Report")

    def test_cross_stage_summary_rejects_impossible_counts(self):
        results = copy.deepcopy(self.results)
        results["reference_summary"] = {
            "models": [
                {
                    "stage": "simple",
                    "label": "Base",
                    "judgments": 2,
                    "correct": 3,
                    "complete_scenes": 1,
                    "both_correct": 1,
                    "parsed": 2,
                }
            ]
        }
        with tempfile.TemporaryDirectory() as temp, self.assertRaises(ValueError):
            generate_report(results, [self.scene], Path(temp), "Report")

    def test_only_http_links_allowed(self):
        self.assertEqual(safe_url("file:///etc/passwd"), "")
        self.assertEqual(safe_url("https://huggingface.co/jobs/test"), "https://huggingface.co/jobs/test")


if __name__ == "__main__":
    unittest.main()

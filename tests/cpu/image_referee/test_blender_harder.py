"""Standalone checks for frozen evaluation-only harder scene plans."""

import sys
import unittest
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.image_referee.blender.harder import make_harder_plan  # noqa: E402


class HarderScenePlanTests(unittest.TestCase):
    def test_plan_is_reproducible_and_evaluation_only(self):
        plan = make_harder_plan(100, 20261207, 512)
        self.assertEqual(plan, make_harder_plan(100, 20261207, 512))
        self.assertNotEqual(plan, make_harder_plan(100, 20261208, 512))
        self.assertEqual(
            Counter(row["scene"]["shape"] for row in plan), {"mug": 25, "chair": 25, "table": 25, "lamp": 25}
        )
        self.assertEqual(Counter(row["correct_candidate"] for row in plan), {"a": 50, "b": 50})
        self.assertEqual({row["split"] for row in plan}, {"test"})
        self.assertEqual(len({row["scene_id"] for row in plan}), 100)
        self.assertTrue(all(row["scene_id"].startswith("hard_") for row in plan))
        self.assertEqual(len({path for row in plan for path in (row["source"], *row["candidates"].values())}), 300)

    def test_every_shape_has_both_defect_axes_and_operations(self):
        plan = make_harder_plan(100, 20261207, 512)
        for shape in ("mug", "chair", "table", "lamp"):
            subset = [row for row in plan if row["scene"]["shape"] == shape]
            self.assertEqual({row["defect"]["axis"] for row in subset}, {"x", "z"})
            self.assertEqual({row["defect"]["operation"] for row in subset}, {"stretch", "compress"})
            self.assertEqual({row["correct_candidate"] for row in subset}, {"a", "b"})
        for row in plan:
            self.assertNotEqual(row["scene"]["source_color"], row["scene"]["target_color"])
            self.assertEqual(row["resolution"], [512, 512])
            self.assertNotIn("defect", row["instruction"].lower())
            self.assertNotIn("candidate", row["instruction"].lower())


if __name__ == "__main__":
    unittest.main()

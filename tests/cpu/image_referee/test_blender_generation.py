"""Standalone stdlib checks; rendering itself is verified with Blender."""

import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.image_referee.blender.generate import make_plan  # noqa: E402


class BlenderPlanTests(unittest.TestCase):
    def test_scene_split_and_label_balance(self):
        plan = make_plan(30, 42, 512)
        self.assertEqual(plan, make_plan(30, 42, 512))
        self.assertNotEqual(plan, make_plan(30, 43, 512))
        self.assertEqual(Counter(r["split"] for r in plan), {"train": 24, "val": 3, "test": 3})
        self.assertEqual(Counter(r["correct_candidate"] for r in plan), {"a": 15, "b": 15})
        paths = [p for r in plan for p in (r["source"], *r["candidates"].values())]
        self.assertEqual(len(set(paths)), 90)
        for split in ("val", "test"):
            subset = [r for r in plan if r["split"] == split]
            self.assertEqual({r["defect"]["axis"] for r in subset}, {"x", "z"})
            self.assertEqual({r["defect"]["operation"] for r in subset}, {"compress", "stretch"})
            self.assertEqual(len({r["scene"]["shape"] for r in subset}), 3)
        for r in plan:
            self.assertTrue(all(r["scene_id"] in p for p in (r["source"], *r["candidates"].values())))
            self.assertNotEqual(r["scene"]["source_color"], r["scene"]["target_color"])
            self.assertNotIn("defect", r["instruction"].lower())
            self.assertNotIn("candidate a", r["instruction"].lower())
        # Every primitive family must support compression and stretching.
        for shape in {r["scene"]["shape"] for r in plan}:
            self.assertEqual(
                {r["defect"]["operation"] for r in plan if r["scene"]["shape"] == shape}, {"compress", "stretch"}
            )

    def test_resume_rejects_changed_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "toy"
            command = [
                sys.executable,
                str(REPO / "scripts/image_referee/blender/generate.py"),
                "--output-dir",
                str(output),
                "--plan-only",
            ]
            subprocess.run(command, check=True, capture_output=True)
            before = (output / "manifest.jsonl").read_bytes()
            subprocess.run([*command, "--resume"], check=True, capture_output=True)
            self.assertEqual(before, (output / "manifest.jsonl").read_bytes())
            changed = subprocess.run([*command, "--resume", "--seed", "99"], capture_output=True)
            self.assertNotEqual(changed.returncode, 0)
            self.assertEqual(json.loads((output / "config.json").read_text())["seed"], 42)
            self.assertEqual(before, (output / "manifest.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()

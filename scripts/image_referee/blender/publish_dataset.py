"""Package verified Blender triplets as a private Hugging Face image dataset."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

import datasets
import PIL
from datasets import Dataset, Features, Image, Value
from huggingface_hub import HfApi
from PIL import Image as PILImage

from scripts.image_referee.blender.benchmark import validate_benchmark
from scripts.image_referee.blender.generate import file_hash, make_plan

REPO = Path(__file__).resolve().parents[3]
DEFAULT_REPO = "qzhang/blender-proportion-referee-v1"
SPLITS = {"train": "train", "val": "validation", "test": "test"}


def validate_source(source: Path) -> tuple[list[dict], dict]:
    config = json.loads((source / "config.json").read_text())
    if config["generator_sha256"] != file_hash(Path(__file__).with_name("generate.py")):
        raise ValueError("Generator differs from the source dataset's frozen generator")
    records = [json.loads(line) for line in (source / "manifest.jsonl").read_text().splitlines()]
    expected = make_plan(config["scenes"], config["seed"], config["resolution"])
    if records != json.loads(json.dumps(expected)):
        raise ValueError("Manifest differs from the frozen deterministic plan")
    image_hashes = set()
    for record in records:
        directory = source / "scenes" / record["scene_id"]
        metadata = json.loads((directory / "metadata.json").read_text())
        if any(metadata.get(k) != v for k, v in record.items()):
            raise ValueError(f"Changed scene labels or parameters: {record['scene_id']}")
        for key, relative in {"source": record["source"], **record["candidates"]}.items():
            path = source / relative
            digest = file_hash(path)
            if digest != metadata["variants"][key]["sha256"] or digest in image_hashes:
                raise ValueError(f"Corrupt or duplicated image: {relative}")
            image_hashes.add(digest)
            with PILImage.open(path) as image:
                image.load()
                if list(image.size) != record["resolution"] or image.mode != "RGB":
                    raise ValueError(f"Unexpected image size or mode: {relative}")
        if config["save_blend"] and file_hash(directory / "scene.blend") != metadata["blend_sha256"]:
            raise ValueError(f"Changed Blender source: {record['scene_id']}")
    return records, config


def package_dataset(source: Path, output: Path, repo_id: str) -> dict:
    settings = json.loads((source / "config.json").read_text())
    records, config = validate_benchmark(source) if settings.get("evaluation_only") else validate_source(source)
    if output.exists():
        raise FileExistsError("Use a fresh export directory")
    if output == REPO or REPO in output.parents:
        raise ValueError("Keep image packages outside the Git checkout")
    output.mkdir(parents=True)
    (output / "data").mkdir()
    features = Features(
        {
            "scene_id": Value("string"),
            "instruction": Value("string"),
            "source_image": Image(),
            "candidate_a": Image(),
            "candidate_b": Image(),
            "correct_candidate": Value("string"),
            "shape": Value("string"),
            "source_color": Value("string"),
            "target_color": Value("string"),
            "defect_axis": Value("string"),
            "defect_scale": Value("float64"),
            "scene_seed": Value("string"),
        }
    )
    counts = {}
    for source_split, target_split in SPLITS.items():
        rows = []
        for r in records:
            if r["split"] != source_split:
                continue
            paths = {
                "source_image": r["source"],
                "candidate_a": r["candidates"]["a"],
                "candidate_b": r["candidates"]["b"],
            }
            rows.append(
                {
                    "scene_id": r["scene_id"],
                    "instruction": r["instruction"],
                    **{
                        column: {"bytes": (source / path).read_bytes(), "path": None} for column, path in paths.items()
                    },
                    "correct_candidate": r["correct_candidate"],
                    "shape": r["scene"]["shape"],
                    "source_color": r["scene"]["source_color"],
                    "target_color": r["scene"]["target_color"],
                    "defect_axis": r["defect"]["axis"],
                    "defect_scale": r["defect"]["scale_factor"],
                    "scene_seed": str(r["seed"]),
                }
            )
        counts[target_split] = len(rows)
        if rows:
            Dataset.from_list(rows, features=features).to_parquet(str(output / "data" / f"{target_split}.parquet"))
    assets = output / "assets"
    assets.mkdir()
    with zipfile.ZipFile(assets / "blender-sources.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for r in records:
            names = ["metadata.json", "scene.blend"] if config["save_blend"] else ["metadata.json"]
            for name in names:
                relative = Path("scenes") / r["scene_id"] / name
                archive.write(source / relative, str(relative))
    provenance = output / "provenance"
    provenance.mkdir()
    for name in ("config.json", "manifest.jsonl", "status.json", "validation.json"):
        if (source / name).is_file():
            shutil.copyfile(source / name, provenance / name)
    report = {
        "dataset_repo": repo_id,
        "private": True,
        "rows": len(records),
        "images": len(records) * 3,
        "splits": counts,
        "correct_candidate_counts": dict(Counter(r["correct_candidate"] for r in records)),
        "generator_sha256": config.get("generator_sha256"),
        "generator_hashes": config.get("generator_hashes"),
        "evaluation_only": config.get("evaluation_only", False),
        "manifest_sha256": file_hash(source / "manifest.jsonl"),
        "source_code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "exporter_sha256": file_hash(Path(__file__)),
        "library_versions": {"datasets": datasets.__version__, "pillow": PIL.__version__},
    }
    split_files = "\n".join(
        f"  - split: {name}\n    path: data/{name}.parquet" for name, count in counts.items() if count
    )
    sample_split = next(name for name, count in counts.items() if count)
    (output / "README.md").write_text(f"""---
language:
- en
tags:
- synthetic
- blender
- image-editing
- preference
- whitecircle-halo-competition
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
{split_files}
---

# {repo_id.split("/")[-1]}

Created for the White Circle Halo Competition. This private working dataset
contains {len(records)} synthetic Blender scenes and {len(records) * 3} original PNG images
embedded in Parquet. Each scene is one row with an original image, two recoloring
candidates, an instruction, and the correct candidate label (`a` or `b`).
One candidate also stretches or compresses the object's width or height.

The splits contain {counts["train"]} train, {counts["validation"]} validation, and
{counts["test"]} test scenes. Every scene's variants stay together. The generator
uses seed {config["seed"]}, Blender 5.3, and {config["resolution"]}×{config["resolution"]} RGB renders.
Candidate A/B labels are balanced overall. Images, labels, and saved Blender files
were checked against the frozen manifest and hashes before packaging.

```python
from datasets import load_dataset

ds = load_dataset("{repo_id}", revision="<commit-sha>", token=True)
row = ds["{sample_split}"][0]
original = row["source_image"]
candidate_a, candidate_b = row["candidate_a"], row["candidate_b"]
```

Feed only the instruction and three images to the referee. Ground-truth fields
(`correct_candidate`, deformation, shape, colors, and seed) are supervision or
analysis metadata; exclude them from model-visible prompts. These controlled
synthetic scenes cannot establish real-world generalization or training gains.
This package preserves raw triplets; Halo message formatting is a separate step.

`assets/blender-sources.zip` contains editable `.blend` files and per-scene
metadata. The original PNG bytes are in the three image columns. `provenance/`
contains the frozen manifest, generator settings, hashes, validation report, and
export provenance. Generator and exporter code live in the private project repo:
https://github.com/qinweizhang/whitecircle-image-referee

Evaluation-only: {config.get("evaluation_only", False)}. Evaluation-only scenes
must not be used for training or prompt tuning. Original and swapped presentations
are correlated observations of one scene. No external image assets or human images were used. Public release and licensing
remain undecided. This dataset has not been used to claim a measured training gain.
""")
    report["files"] = {str(p.relative_to(output)): file_hash(p) for p in output.rglob("*") if p.is_file()}
    (provenance / "export.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--push", action="store_true", help="Create a private dataset and upload the package.")
    args = parser.parse_args()
    report = package_dataset(args.source.resolve(), args.output.resolve(), args.repo_id)
    if args.push:
        api = HfApi()
        owner = args.repo_id.split("/", 1)[0]
        if api.whoami()["name"] != owner:
            raise ValueError("Authenticate as the dataset owner before creating it")
        api.create_repo(args.repo_id, repo_type="dataset", private=True, exist_ok=False)
        if not api.repo_info(args.repo_id, repo_type="dataset").private:
            raise ValueError("Refusing to upload to a public dataset")
        commit = api.upload_folder(
            repo_id=args.repo_id,
            repo_type="dataset",
            folder_path=str(args.output),
            commit_message=f"Add {report['rows']} verified Blender proportion-distortion scenes",
        )
        report["revision"] = commit.oid
        report["url"] = f"https://huggingface.co/datasets/{args.repo_id}"
        args.output.with_suffix(".receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

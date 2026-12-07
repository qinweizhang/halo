"""Generate a scene-split Blender training set without touching frozen evaluations."""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.image_referee.blender.generate import file_hash, write_json  # noqa: E402


def make_training_plan(scenes: int, seed: int, resolution: int, validation_fraction: float) -> list[dict]:
    if scenes < 20 or not 0.05 <= validation_fraction <= 0.2:
        raise ValueError("Use at least 20 scenes and a validation fraction from 0.05 to 0.2")
    harder = importlib.import_module("scripts.image_referee.blender.harder")
    records = harder.make_harder_plan(scenes, seed, resolution)
    order = list(range(scenes))
    random.Random(seed + 101).shuffle(order)
    validation = set(order[: max(1, round(scenes * validation_fraction))])
    for index, record in enumerate(records):
        scene_id = f"train_{index:05d}"
        record["scene_id"] = scene_id
        record["split"] = "test" if index in validation else "train"
        record["source"] = f"scenes/{scene_id}/source.png"
        record["candidates"] = {key: f"scenes/{scene_id}/candidate_{key}.png" for key in ("a", "b")}
        record["dataset_role"] = "validation" if index in validation else "training"
        record["benchmark_stage"] = "training"
    return records


def generator_hashes() -> dict[str, str]:
    directory = Path(__file__).parent
    return {
        name: file_hash(directory / name)
        for name in ("training.py", "harder.py", "harder_training.py", "generate.py")
    }


def validate_training_set(root: Path) -> tuple[list[dict], dict]:
    config = json.loads((root / "config.json").read_text())
    if config["generator_hashes"] != generator_hashes():
        raise ValueError("Training generator code differs from the frozen plan")
    expected = make_training_plan(
        config["scenes"], config["seed"], config["resolution"], config["validation_fraction"]
    )
    records = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines() if line.strip()]
    if records != json.loads(json.dumps(expected)):
        raise ValueError("Training manifest differs from the frozen scene plan")
    seen = set()
    for record in records:
        directory = root / "scenes" / record["scene_id"]
        metadata = json.loads((directory / "metadata.json").read_text())
        if any(metadata.get(key) != value for key, value in record.items()):
            raise ValueError(f"Changed metadata: {record['scene_id']}")
        for key, relative in {"source": record["source"], **record["candidates"]}.items():
            digest = file_hash(root / relative)
            if digest != metadata["variants"][key]["sha256"] or digest in seen:
                raise ValueError(f"Corrupt or duplicated training image: {relative}")
            seen.add(digest)
    return records, config


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--render-start", type=int, default=0)
    parser.add_argument("--render-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    root = args.output_dir.resolve()
    if root == REPO or REPO in root.parents:
        parser.error("Store generated training data outside the Git checkout")
    records = make_training_plan(args.scenes, args.seed, args.resolution, args.validation_fraction)
    config = {
        "schema_version": 1,
        "stage": "training",
        "scenes": args.scenes,
        "seed": args.seed,
        "resolution": args.resolution,
        "validation_fraction": args.validation_fraction,
        "generator_hashes": generator_hashes(),
    }
    manifest = "".join(json.dumps(record) + "\n" for record in records)
    if root.exists():
        if not args.resume or json.loads((root / "config.json").read_text()) != config:
            parser.error("Existing output differs; use a fresh directory or matching --resume")
        if (root / "manifest.jsonl").read_text() != manifest:
            parser.error("Frozen training manifest changed")
    else:
        root.mkdir(parents=True)
        write_json(root / "config.json", config)
        (root / "manifest.jsonl").write_text(manifest)

    harder = importlib.import_module("scripts.image_referee.blender.harder_training")
    completed = 0
    stop = None if args.render_limit is None else args.render_start + args.render_limit
    for record in records[args.render_start:stop]:
        metadata_path = root / "scenes" / record["scene_id"] / "metadata.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            if any(metadata.get(key) != value for key, value in record.items()):
                raise ValueError(f"Changed scene metadata: {record['scene_id']}")
            for key, relative in {"source": record["source"], **record["candidates"]}.items():
                if file_hash(root / relative) != metadata["variants"][key]["sha256"]:
                    raise ValueError(f"Changed training image: {relative}")
        else:
            harder.render_harder_scene(record, root, save_blend=False)
            print(f"Rendered {record['scene_id']} ({record['split']})", flush=True)
        completed += 1
    completed = sum((root / "scenes" / record["scene_id"] / "metadata.json").is_file() for record in records)
    write_json(
        root / "status.json",
        {"planned_scenes": len(records), "rendered_scenes": completed, "complete": completed == len(records)},
    )
    if completed == len(records):
        validate_training_set(root)


if __name__ == "__main__":
    main()

"""Generate frozen, evaluation-only Blender benchmarks without changing v1 data."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.image_referee.blender.generate import file_hash, make_plan, render_scene, write_json  # noqa: E402


def make_benchmark_plan(stage: str, scenes: int, seed: int, resolution: int) -> list[dict]:
    if stage == "harder":
        return importlib.import_module("scripts.image_referee.blender.harder").make_harder_plan(
            scenes, seed, resolution
        )
    if stage != "simple":
        raise ValueError("Unknown benchmark stage")
    records = make_plan(scenes, seed, resolution)
    for r in records:
        r["scene_id"] = r["scene_id"].replace("scene_", "simple_")
        r["split"] = "test"
        r["benchmark_stage"] = "simple"
        r["source"] = f"scenes/{r['scene_id']}/source.png"
        r["candidates"] = {k: f"scenes/{r['scene_id']}/candidate_{k}.png" for k in ("a", "b")}
    return records


def generator_hashes(stage: str) -> dict:
    names = ["generate.py", "benchmark.py"] + (["harder.py"] if stage == "harder" else [])
    return {name: file_hash(Path(__file__).with_name(name)) for name in names}


def validate_benchmark(root: Path) -> tuple[list[dict], dict]:
    config = json.loads((root / "config.json").read_text())
    if config["generator_hashes"] != generator_hashes(config["stage"]):
        raise ValueError("Benchmark generator code differs from the frozen source")
    expected = make_benchmark_plan(config["stage"], config["scenes"], config["seed"], config["resolution"])
    records = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    if records != json.loads(json.dumps(expected)):
        raise ValueError("Benchmark manifest differs from the frozen plan")
    seen = set()
    for r in records:
        directory = root / "scenes" / r["scene_id"]
        metadata = json.loads((directory / "metadata.json").read_text())
        if any(metadata.get(k) != v for k, v in r.items()):
            raise ValueError(f"Changed scene metadata: {r['scene_id']}")
        for key, relative in {"source": r["source"], **r["candidates"]}.items():
            digest = file_hash(root / relative)
            if digest != metadata["variants"][key]["sha256"] or digest in seen:
                raise ValueError(f"Corrupt or duplicate benchmark image: {relative}")
            seen.add(digest)
        if config["save_blend"] and file_hash(directory / "scene.blend") != metadata["blend_sha256"]:
            raise ValueError("Corrupt Blender source")
    return records, config


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["simple", "harder"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--save-blend", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--render-limit", type=int)
    args = parser.parse_args(argv)
    root = args.output_dir.resolve()
    if root == REPO or REPO in root.parents:
        parser.error("Generated data must be outside Git")
    if args.render_limit is not None and args.render_limit < 1:
        parser.error("Render limit must be positive")
    records = make_benchmark_plan(args.stage, args.scenes, args.seed, args.resolution)
    config = {
        "schema_version": 1,
        "stage": args.stage,
        "scenes": args.scenes,
        "seed": args.seed,
        "resolution": args.resolution,
        "save_blend": args.save_blend,
        "evaluation_only": True,
        "generator_hashes": generator_hashes(args.stage),
    }
    manifest = "".join(json.dumps(r) + "\n" for r in records)
    if root.exists():
        if not args.resume or json.loads((root / "config.json").read_text()) != config:
            parser.error("Existing benchmark config differs; use a fresh directory")
        if (root / "manifest.jsonl").read_text() != manifest:
            parser.error("Frozen manifest changed")
    else:
        root.mkdir(parents=True)
        write_json(root / "config.json", config)
        (root / "manifest.jsonl").write_text(manifest)
    if args.plan_only:
        return
    render = (
        render_scene
        if args.stage == "simple"
        else importlib.import_module("scripts.image_referee.blender.harder").render_harder_scene
    )
    for r in records[: args.render_limit]:
        metadata_path = root / "scenes" / r["scene_id"] / "metadata.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            if any(json.dumps(metadata.get(k), sort_keys=True) != json.dumps(v, sort_keys=True) for k, v in r.items()):
                raise ValueError("Completed metadata changed")
            for key, relative in {"source": r["source"], **r["candidates"]}.items():
                if file_hash(root / relative) != metadata["variants"][key]["sha256"]:
                    raise ValueError("Completed image changed")
            if args.save_blend and file_hash(metadata_path.parent / "scene.blend") != metadata["blend_sha256"]:
                raise ValueError("Completed Blender source changed")
            continue
        render(r, root, args.save_blend)
        print(f"Rendered {r['scene_id']}", flush=True)
    completed = sum((root / "scenes" / r["scene_id"] / "metadata.json").exists() for r in records)
    write_json(
        root / "status.json",
        {
            "planned_scenes": len(records),
            "completed_scenes": completed,
            "complete": completed == len(records),
            "evaluation_only": True,
        },
    )
    if completed == len(records):
        validate_benchmark(root)


if __name__ == "__main__":
    main()

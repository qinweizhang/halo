"""Render controlled recoloring pairs with object-only proportion defects.

Run with Blender's Python: blender --background --factory-startup
--python-exit-code 1 --python scripts/image_referee/blender/generate.py --
--output-dir /absolute/path/out --scenes 30
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

try:
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
except ModuleNotFoundError:
    bpy = None

VERSION = 1
PALETTE = {
    "red": (0.65, 0.035, 0.025),
    "blue": (0.025, 0.12, 0.65),
    "green": (0.035, 0.45, 0.10),
    "yellow": (0.85, 0.60, 0.025),
    "purple": (0.35, 0.035, 0.55),
    "orange": (0.85, 0.20, 0.025),
}
SHAPES = ("box", "cylinder", "ellipsoid", "bottle")


def make_plan(scenes: int, seed: int, resolution: int) -> list[dict]:
    """Assign scene splits and candidate positions before rendering variants."""
    if scenes < 10 or not 64 <= resolution <= 512:
        raise ValueError("Use at least 10 scenes and a resolution between 64 and 512")
    ids = list(range(scenes))
    random.Random(seed).shuffle(ids)
    holdout = max(1, scenes // 10)
    winners = ["a" if i % 2 == 0 else "b" for i in range(scenes)]
    random.Random(seed + 1).shuffle(winners)
    shapes = [SHAPES[i % len(SHAPES)] for i in range(scenes)]
    random.Random(seed + 2).shuffle(shapes)
    combinations = [(axis, factor) for axis in ("x", "z") for factor in (0.65, 0.75, 1.30, 1.45)]
    defects = [combinations[i % len(combinations)] for i in range(scenes)]
    random.Random(seed + 3).shuffle(defects)
    records = []
    for i in range(scenes):
        scene_seed = int.from_bytes(hashlib.sha256(f"{seed}:{i}".encode()).digest()[:8], "big")
        rng = random.Random(scene_seed)
        source, target = rng.sample(list(PALETTE), 2)
        shape = shapes[i]
        # Width and height remain visible from these near-front camera angles.
        axis, factor = defects[i]
        # Separate random draws keep nuisance variation independent of the label.
        scene_id = f"scene_{i:05d}"
        records.append(
            {
                "schema_version": VERSION,
                "scene_id": scene_id,
                "split": "train",
                "seed": scene_seed,
                "resolution": [resolution, resolution],
                "instruction": f"Change the central {shape} from {source} to {target}. "
                "Preserve its shape, proportions, position, and everything else.",
                "source": f"scenes/{scene_id}/source.png",
                "candidates": {k: f"scenes/{scene_id}/candidate_{k}.png" for k in ("a", "b")},
                "correct_candidate": winners[i],
                "failure_mode": "proportion_distortion",
                "defect": {"axis": axis, "scale_factor": factor, "operation": "compress" if factor < 1 else "stretch"},
                "scene": {
                    "shape": shape,
                    "dimensions": [rng.uniform(0.9, 1.2), rng.uniform(0.8, 1.0), rng.uniform(1.3, 1.65)],
                    "source_color": source,
                    "target_color": target,
                    "source_rgb_linear": PALETTE[source],
                    "target_rgb_linear": PALETTE[target],
                    "roughness": rng.uniform(0.38, 0.65),
                    "floor_rgb_linear": [rng.uniform(0.22, 0.32)] * 3,
                    "camera_azimuth_degrees": rng.uniform(-22, 22),
                    "camera_elevation_degrees": rng.uniform(18, 27),
                    "camera_ortho_scale": 5.6,
                    "light_location": [rng.uniform(-3.5, -2.0), -4.0, rng.uniform(5.0, 7.0)],
                    "light_energy": rng.uniform(650, 950),
                    "light_size": 4.0,
                },
            }
        )
    # Greedy coverage retains deterministic scene grouping while representing
    # both defect axes, both operations, and multiple shapes in tiny holdouts.
    remaining = ids.copy()
    for split in ("val", "test"):
        covered = set()
        for _ in range(holdout):

            def attributes(index):
                r = records[index]
                return {
                    ("axis", r["defect"]["axis"]),
                    ("operation", r["defect"]["operation"]),
                    ("shape", r["scene"]["shape"]),
                }

            selected = max(remaining, key=lambda index: len(attributes(index) - covered))
            covered.update(attributes(selected))
            records[selected]["split"] = split
            remaining.remove(selected)
    return records


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_scene(record: dict, output: Path, save_blend: bool) -> dict:
    """Build one scene, then mutate only the target's color and root scale."""
    if bpy is None:
        raise RuntimeError("Rendering requires Blender's Python; use blender --background --python <script> -- ...")

    started = time.monotonic()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = record["resolution"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.dither_intensity = 0
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.28, 0.28, 0.28, 1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    p = record["scene"]

    def material(name, color, roughness=0.6):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Roughness"].default_value = roughness
        return mat

    target_mat = material("Target", p["source_rgb_linear"], p["roughness"])
    target_bsdf = target_mat.node_tree.nodes["Principled BSDF"]
    bpy.ops.object.empty_add(location=(0, 0, 0))
    root = bpy.context.object
    root.name = "TargetRoot"
    parts = []

    def primitive(kind, dimensions, location, mat, parent=None):
        if kind == "box":
            bpy.ops.mesh.primitive_cube_add(size=1, location=location)
        elif kind == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.5, depth=1, location=location)
        else:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.5, location=location)
        obj = bpy.context.object
        obj.dimensions = dimensions
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.data.materials.append(mat)
        obj.parent = parent
        if kind != "box":
            for polygon in obj.data.polygons:
                polygon.use_smooth = len(polygon.vertices) == 4
        return obj

    width, depth, height = p["dimensions"]
    if p["shape"] == "bottle":
        parts.append(primitive("cylinder", (width, depth, height * 0.72), (0, 0, height * 0.36), target_mat, root))
        parts.append(
            primitive("cylinder", (width * 0.42, depth * 0.42, height * 0.30), (0, 0, height * 0.85), target_mat, root)
        )
    else:
        parts.append(primitive(p["shape"], (width, depth, height), (0, 0, height / 2), target_mat, root))
    for index, obj in enumerate(parts):
        obj.name = f"TargetPart{index}"

    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -0.015))
    bpy.context.object.data.materials.append(material("Floor", p["floor_rgb_linear"]))
    neutral = material("Surroundings", (0.42, 0.42, 0.42))
    primitive("box", (0.45, 0.45, 0.55), (-1.9, 0.5, 0.275), neutral)
    primitive("cylinder", (0.5, 0.5, 0.4), (1.9, 0.7, 0.2), neutral)
    bpy.ops.object.light_add(type="AREA", location=p["light_location"])
    light = bpy.context.object
    light.data.energy = p["light_energy"]
    light.data.shape = "DISK"
    light.data.size = p["light_size"]
    light.rotation_euler = (Vector((0, 0, 0.7)) - light.location).to_track_quat("-Z", "Y").to_euler()
    azimuth = math.radians(p["camera_azimuth_degrees"])
    elevation = math.radians(p["camera_elevation_degrees"])
    look_at = Vector((0, 0, 0.95))
    direction = Vector(
        (math.sin(azimuth) * math.cos(elevation), -math.cos(azimuth) * math.cos(elevation), math.sin(elevation))
    )
    bpy.ops.object.camera_add(location=look_at + direction * 8)
    camera = bpy.context.object
    camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = p["camera_ortho_scale"]
    scene.camera = camera
    paths = {"source": record["source"], **record["candidates"]}
    variants = {}
    for key, relative in paths.items():
        faulty = key != "source" and key != record["correct_candidate"]
        color = p["source_rgb_linear"] if key == "source" else p["target_rgb_linear"]
        target_bsdf.inputs["Base Color"].default_value = (*color, 1)
        root.scale = (1, 1, 1)
        if faulty:
            root.scale["xyz".index(record["defect"]["axis"])] = record["defect"]["scale_factor"]
        bpy.context.view_layer.update()
        projected = [
            world_to_camera_view(scene, camera, obj.matrix_world @ Vector(corner))
            for obj in parts
            for corner in obj.bound_box
        ]
        if not all(0.03 < v.x < 0.97 and 0.03 < v.y < 0.97 and v.z > 0 for v in projected):
            raise ValueError(f"Target would be clipped in {record['scene_id']} / {key}")
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        variants[key] = {
            "sha256": file_hash(path),
            "target_scale": list(root.scale),
            "target_color_linear": color,
            "defect": faulty,
            "projected_bounds": [
                min(v.x for v in projected),
                min(v.y for v in projected),
                max(v.x for v in projected),
                max(v.y for v in projected),
            ],
        }
    if save_blend:
        # Save the source state so the scene opens without an applied defect.
        root.scale = (1, 1, 1)
        target_bsdf.inputs["Base Color"].default_value = (*p["source_rgb_linear"], 1)
        bpy.ops.wm.save_as_mainfile(filepath=str(output / "scenes" / record["scene_id"] / "scene.blend"))
    metadata = {
        **record,
        "blender_version": bpy.app.version_string,
        "engine": scene.render.engine,
        "variants": variants,
        "render_seconds": round(time.monotonic() - started, 3),
    }
    if save_blend:
        metadata["blend_sha256"] = file_hash(output / "scenes" / record["scene_id"] / "scene.blend")
    write_json(output / "scenes" / record["scene_id"] / "metadata.json", metadata)
    return metadata


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--render-limit", type=int, default=None, help="Render only the first N planned scenes.")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Verify completed images and skip them.")
    parser.add_argument("--save-blend", action="store_true")
    args = parser.parse_args(argv)
    if args.render_limit is not None and args.render_limit < 1:
        parser.error("--render-limit must be positive")
    output = args.output_dir.resolve()
    repo = Path(__file__).resolve().parents[3]
    if output == repo or repo in output.parents:
        parser.error("Store generated data outside the Git checkout")
    try:
        records = make_plan(args.scenes, args.seed, args.resolution)
    except ValueError as exc:
        parser.error(str(exc))
    config = {
        "schema_version": VERSION,
        "scenes": args.scenes,
        "seed": args.seed,
        "resolution": args.resolution,
        "save_blend": args.save_blend,
        "generator_sha256": file_hash(Path(__file__)),
    }
    if output.exists():
        if not args.resume or not (output / "config.json").is_file():
            parser.error("Output already exists; use a fresh directory or --resume")
        if json.loads((output / "config.json").read_text()) != config:
            parser.error("Resume config differs from the saved plan")
    else:
        output.mkdir(parents=True)
        write_json(output / "config.json", config)
        (output / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    if (output / "manifest.jsonl").read_text() != "".join(json.dumps(r) + "\n" for r in records):
        parser.error("Saved manifest differs from the deterministic plan")
    if args.plan_only:
        print(f"Planned {len(records)} scenes / {len(records) * 3} images in {output}")
        return
    for record in records[: args.render_limit]:
        metadata_path = output / "scenes" / record["scene_id"] / "metadata.json"
        if metadata_path.is_file():
            saved = json.loads(metadata_path.read_text())
            if any(
                json.dumps(saved.get(k), sort_keys=True) != json.dumps(v, sort_keys=True) for k, v in record.items()
            ):
                raise ValueError(f"Scene metadata differs from the frozen plan: {record['scene_id']}")
            paths = {"source": record["source"], **record["candidates"]}
            if not all(
                (output / p).is_file() and file_hash(output / p) == saved["variants"][k]["sha256"]
                for k, p in paths.items()
            ):
                raise ValueError(f"Completed scene is corrupt: {record['scene_id']}")
            if args.save_blend:
                blend = metadata_path.parent / "scene.blend"
                if not blend.is_file() or file_hash(blend) != saved.get("blend_sha256"):
                    raise ValueError(f"Saved Blender scene is missing or corrupt: {record['scene_id']}")
            print(f"Verified and skipped {record['scene_id']}", flush=True)
            continue
        result = render_scene(record, output, args.save_blend)
        print(f"Rendered {record['scene_id']} ({record['split']}) in {result['render_seconds']}s", flush=True)
    complete = sum((output / "scenes" / r["scene_id"] / "metadata.json").is_file() for r in records)
    write_json(
        output / "status.json",
        {"planned_scenes": len(records), "completed_scenes": complete, "complete": complete == len(records)},
    )


if __name__ == "__main__":
    main()

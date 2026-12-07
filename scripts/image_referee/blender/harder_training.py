"""CPU-Cycles renderer for Blender referee training scenes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

from scripts.image_referee.blender.generate import PALETTE, file_hash, write_json

try:
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
except ModuleNotFoundError:
    bpy = None

SHAPES = ("mug", "chair", "table", "lamp")


def make_harder_plan(scenes: int, seed: int, resolution: int) -> list[dict]:
    """Return deterministic, evaluation-only plans with independent label allocation."""
    if scenes < 4 or not 64 <= resolution <= 512:
        raise ValueError("Use at least four scenes and a resolution between 64 and 512")
    shapes = [SHAPES[i % len(SHAPES)] for i in range(scenes)]
    winners = ["a" if i % 2 == 0 else "b" for i in range(scenes)]
    combinations = [(axis, factor) for axis in ("x", "z") for factor in (0.65, 0.75, 1.30, 1.45)]
    defects = [combinations[i % len(combinations)] for i in range(scenes)]
    random.Random(seed + 11).shuffle(shapes)
    random.Random(seed + 23).shuffle(winners)
    random.Random(seed + 37).shuffle(defects)
    records = []
    for index in range(scenes):
        scene_seed = int.from_bytes(hashlib.sha256(f"hard:{seed}:{index}".encode()).digest()[:8], "big")
        rng = random.Random(scene_seed)
        source, target = rng.sample(list(PALETTE), 2)
        shape = shapes[index]
        axis, factor = defects[index]
        scene_id = f"hard_{index:05d}"
        records.append(
            {
                "schema_version": 1,
                "scene_id": scene_id,
                "split": "test",
                "seed": scene_seed,
                "resolution": [resolution, resolution],
                "instruction": f"Change the central {shape} from {source} to {target}. "
                "Preserve its shape, proportions, position, and everything else.",
                "source": f"scenes/{scene_id}/source.png",
                "candidates": {key: f"scenes/{scene_id}/candidate_{key}.png" for key in ("a", "b")},
                "correct_candidate": winners[index],
                "failure_mode": "proportion_distortion",
                "defect": {"axis": axis, "scale_factor": factor, "operation": "compress" if factor < 1 else "stretch"},
                "scene": {
                    "shape": shape,
                    "dimensions": [rng.uniform(1.15, 1.40), rng.uniform(0.90, 1.10), rng.uniform(1.40, 1.75)],
                    "source_color": source,
                    "target_color": target,
                    "source_rgb_linear": list(PALETTE[source]),
                    "target_rgb_linear": list(PALETTE[target]),
                    "roughness": rng.uniform(0.38, 0.65),
                    "camera_azimuth_degrees": rng.uniform(-32, 32),
                    "camera_elevation_degrees": rng.uniform(20, 32),
                    "camera_ortho_scale": 6.5,
                    "light_location": [rng.uniform(-4.2, -2.0), -4.0, rng.uniform(5.5, 7.5)],
                    "light_energy": rng.uniform(850, 1150),
                    "light_size": 4.0,
                    "floor_rgb_linear": [rng.uniform(0.20, 0.30), rng.uniform(0.15, 0.22), rng.uniform(0.10, 0.17)],
                    "wall_rgb_linear": [rng.uniform(0.35, 0.48)] * 3,
                    "environment_seed": rng.randrange(2**31),
                    "complexity": "procedural_objects_textures_furniture",
                },
            }
        )
    return records


def render_harder_scene(record: dict, output: Path, save_blend: bool) -> dict:
    """Render a fixed furnished scene while changing only target color and scale."""
    if bpy is None:
        raise RuntimeError("Rendering requires Blender's Python")
    started = time.monotonic()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    # The Mac's headless process cannot access Metal. CPU Cycles remains deterministic
    # and renders the same controlled geometry/materials without a display device.
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = record["resolution"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.dither_intensity = 0
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.30, 0.30, 0.30, 1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.65
    p = record["scene"]
    rng = random.Random(p["environment_seed"])

    def material(name, color, roughness=0.65, texture=False):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        bsdf = nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Roughness"].default_value = roughness
        if texture:
            noise = nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 13
            noise.inputs["Detail"].default_value = 2
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.12
            bump.inputs["Distance"].default_value = 0.035
            mat.node_tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
            mat.node_tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        return mat

    target_mat = material("Target", p["source_rgb_linear"], p["roughness"], True)
    target_bsdf = target_mat.node_tree.nodes["Principled BSDF"]
    bpy.ops.object.empty_add(location=(0, 0, 0))
    root = bpy.context.object
    root.name = "TargetRoot"
    parts = []

    def primitive(kind, dimensions, location, mat, parent=None, bevel=0):
        if kind == "box":
            bpy.ops.mesh.primitive_cube_add(size=1, location=location)
        elif kind == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.5, depth=1, location=location)
        elif kind == "cone":
            bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=0.5, radius2=0.30, depth=1, location=location)
        else:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.5, location=location)
        obj = bpy.context.object
        obj.dimensions = dimensions
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.data.materials.append(mat)
        obj.parent = parent
        if kind == "box" and bevel:
            modifier = obj.modifiers.new("SoftEdges", "BEVEL")
            modifier.width = bevel
            modifier.segments = 2
        elif kind != "box":
            for polygon in obj.data.polygons:
                polygon.use_smooth = len(polygon.vertices) == 4
        if parent == root:
            parts.append(obj)
        return obj

    width, depth, height = p["dimensions"]
    if p["shape"] == "mug":
        # A closed-bottom shell gives the cup a visible opening rather than a solid top.
        radius, inner = width * 0.34, width * 0.29
        vertices = []
        for z, r in ((0, radius), (height, radius), (height, inner), (height * 0.10, inner)):
            vertices.extend(
                (math.cos(a * math.tau / 64) * r, math.sin(a * math.tau / 64) * r * depth / width, z)
                for a in range(64)
            )
        faces = []
        for ring in range(3):
            for index in range(64):
                nxt = (index + 1) % 64
                faces.append((ring * 64 + index, ring * 64 + nxt, (ring + 1) * 64 + nxt, (ring + 1) * 64 + index))
        faces.extend((tuple(reversed(range(64))), tuple(range(192, 256))))
        mesh = bpy.data.meshes.new("MugShell")
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        shell = bpy.data.objects.new("MugShell", mesh)
        scene.collection.objects.link(shell)
        shell.parent = root
        shell.data.materials.append(target_mat)
        for polygon in shell.data.polygons:
            polygon.use_smooth = len(polygon.vertices) == 4
        parts.append(shell)
        bpy.ops.mesh.primitive_torus_add(
            major_segments=64,
            minor_segments=16,
            location=(radius + height * 0.11, 0, height * 0.53),
            rotation=(math.pi / 2, 0, 0),
            major_radius=height * 0.23,
            minor_radius=height * 0.045,
        )
        handle = bpy.context.object
        handle.parent = root
        handle.data.materials.append(target_mat)
        for polygon in handle.data.polygons:
            polygon.use_smooth = True
        parts.append(handle)
    elif p["shape"] == "chair":
        seat_z = height * 0.45
        primitive("box", (width, depth, height * 0.10), (0, 0, seat_z), target_mat, root, 0.035)
        for x in (-width * 0.38, width * 0.38):
            for y in (-depth * 0.36, depth * 0.36):
                primitive("box", (width * 0.11, depth * 0.12, seat_z), (x, y, seat_z / 2), target_mat, root, 0.015)
        primitive(
            "box", (width, depth * 0.12, height * 0.47), (0, depth * 0.42, height * 0.765), target_mat, root, 0.03
        )
        for x in (-width * 0.36, width * 0.36):
            primitive(
                "box",
                (width * 0.10, depth * 0.12, height * 0.18),
                (x, depth * 0.42, height * 0.54),
                target_mat,
                root,
                0.01,
            )
    elif p["shape"] == "table":
        primitive("box", (width * 1.15, depth * 1.2, height * 0.10), (0, 0, height * 0.95), target_mat, root, 0.04)
        for x in (-width * 0.43, width * 0.43):
            for y in (-depth * 0.44, depth * 0.44):
                primitive(
                    "box", (width * 0.10, depth * 0.12, height * 0.92), (x, y, height * 0.46), target_mat, root, 0.015
                )
    else:
        primitive("cylinder", (width * 0.68, depth * 0.68, height * 0.06), (0, 0, height * 0.03), target_mat, root)
        primitive("cylinder", (width * 0.10, width * 0.10, height * 0.72), (0, 0, height * 0.40), target_mat, root)
        primitive("cone", (width, depth, height * 0.32), (0, 0, height * 0.84), target_mat, root)
    for index, obj in enumerate(parts):
        obj.name = f"TargetPart{index}"

    floor_mat = material("WoodFloor", p["floor_rgb_linear"], texture=True)
    nodes = floor_mat.node_tree.nodes
    checker = nodes.new("ShaderNodeTexChecker")
    checker.inputs["Color1"].default_value = (*p["floor_rgb_linear"], 1)
    checker.inputs["Color2"].default_value = (*(c * 0.80 for c in p["floor_rgb_linear"]), 1)
    checker.inputs["Scale"].default_value = 20
    floor_mat.node_tree.links.new(checker.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
    primitive("box", (100, 100, 0.04), (0, 0, -0.035), floor_mat)
    wall = material("Plaster", p["wall_rgb_linear"], texture=True)
    primitive("box", (18, 0.1, 8), (0, 4.0, 3.95), wall)
    neutral = material("Furniture", (0.19, 0.22, 0.24), texture=True)
    paper = material("BookPages", (0.72, 0.69, 0.59))
    # Side furniture is behind the target and outside its maximum projected width.
    for side in (-1, 1):
        x = side * 2.45
        primitive("box", (0.85, 0.70, 0.12), (x, 1.25, 0.95), neutral, bevel=0.03)
        for dx in (-0.31, 0.31):
            for dy in (-0.24, 0.24):
                primitive("box", (0.08, 0.08, 0.92), (x + dx, 1.25 + dy, 0.46), neutral)
        book_mat = material(
            f"BookCover{side}", (rng.uniform(0.15, 0.28), rng.uniform(0.15, 0.28), rng.uniform(0.15, 0.28))
        )
        primitive("box", (0.47, 0.37, 0.08), (x, 1.25, 1.06), book_mat, bevel=0.01)
        primitive("box", (0.43, 0.34, 0.045), (x, 1.25, 1.10), paper)
        primitive("ellipsoid", (0.24, 0.24, 0.35), (x + side * 0.20, 1.35, 1.30), neutral)
    frame = material("PictureFrame", (0.15, 0.10, 0.06), texture=True)
    primitive("box", (1.1, 0.08, 0.80), (-2.0, 3.88, 2.45), frame, bevel=0.02)
    primitive("box", (0.93, 0.025, 0.64), (-2.0, 3.82, 2.45), paper)
    primitive("box", (0.80, 0.08, 1.10), (2.1, 3.88, 2.60), frame, bevel=0.02)
    primitive("box", (0.64, 0.025, 0.93), (2.1, 3.82, 2.60), paper)

    bpy.ops.object.light_add(type="AREA", location=p["light_location"])
    light = bpy.context.object
    light.data.energy = p["light_energy"]
    light.data.shape = "DISK"
    light.data.size = p["light_size"]
    light.rotation_euler = (Vector((0, 0, 0.8)) - light.location).to_track_quat("-Z", "Y").to_euler()
    azimuth = math.radians(p["camera_azimuth_degrees"])
    elevation = math.radians(p["camera_elevation_degrees"])
    direction = Vector(
        (math.sin(azimuth) * math.cos(elevation), -math.cos(azimuth) * math.cos(elevation), math.sin(elevation))
    )
    look_at = Vector((0, 0, 1.05))
    bpy.ops.object.camera_add(location=look_at + direction * 9)
    camera = bpy.context.object
    camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = p["camera_ortho_scale"]
    scene.camera = camera
    variants = {}
    for key, relative in {"source": record["source"], **record["candidates"]}.items():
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
        if not all(0.04 < v.x < 0.96 and 0.04 < v.y < 0.96 and v.z > 0 for v in projected):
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
        root.scale = (1, 1, 1)
        target_bsdf.inputs["Base Color"].default_value = (*p["source_rgb_linear"], 1)
        scene.render.filepath = str(output / record["source"])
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
    parser.add_argument("--scenes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--resolution", type=int, default=512)
    args = parser.parse_args(argv)
    print(json.dumps(make_harder_plan(args.scenes, args.seed, args.resolution), indent=2))


if __name__ == "__main__":
    main()

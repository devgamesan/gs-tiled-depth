#!/usr/bin/env python3
"""Compare two reconstructed meshes in fixed camera views using Open3D ray casts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

WIDTH = 960
HEIGHT = 720
FOV_Y_DEGREES = 60.0
VIEW_NAMES = ("west_closeup", "central_closeup", "ground_closeup")
SURFACE_SAMPLE_COUNT = 100_000
SURFACE_QUERY_BATCH = 20_000


def _load_scene(
    path: Path,
) -> tuple[o3d.t.geometry.RaycastingScene, int, int, np.ndarray]:
    import trimesh

    from gs_tiled_depth.meshio import load_mesh

    mesh = load_mesh(path)
    vertex_count = len(mesh.vertices)
    face_count = len(mesh.faces)
    surface_samples, _ = trimesh.sample.sample_surface(mesh, SURFACE_SAMPLE_COUNT, seed=42)
    vertices = o3d.core.Tensor(
        np.ascontiguousarray(mesh.vertices, dtype=np.float32), dtype=o3d.core.Dtype.Float32
    )
    triangles = o3d.core.Tensor(
        np.ascontiguousarray(mesh.faces, dtype=np.uint32), dtype=o3d.core.Dtype.UInt32
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(vertices, triangles)
    return scene, vertex_count, face_count, surface_samples


def _rays(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    camera_to_world = np.column_stack((right, down, forward))

    focal = HEIGHT / (2.0 * math.tan(math.radians(FOV_Y_DEGREES) / 2.0))
    columns = (np.arange(WIDTH, dtype=np.float32) + 0.5 - WIDTH / 2.0) / focal
    rows = (np.arange(HEIGHT, dtype=np.float32) + 0.5 - HEIGHT / 2.0) / focal
    x, y = np.meshgrid(columns, rows)
    camera_directions = np.stack((x, y, np.ones_like(x)), axis=-1)
    directions = camera_directions @ camera_to_world.T
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    origins = np.broadcast_to(eye.astype(np.float32), directions.shape)
    return np.ascontiguousarray(np.concatenate((origins, directions), axis=-1), dtype=np.float32)


def _cast(scene: o3d.t.geometry.RaycastingScene, rays: np.ndarray) -> np.ndarray:
    result = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
    return result["t_hit"].numpy().reshape(HEIGHT, WIDTH)


def _surface_distances(scene: o3d.t.geometry.RaycastingScene, samples: np.ndarray) -> np.ndarray:
    distances = []
    for start in range(0, len(samples), SURFACE_QUERY_BATCH):
        query = o3d.core.Tensor(
            np.ascontiguousarray(samples[start : start + SURFACE_QUERY_BATCH], dtype=np.float32),
            dtype=o3d.core.Dtype.Float32,
        )
        closest = scene.compute_closest_points(query)["points"].numpy()
        distances.append(
            np.linalg.norm(samples[start : start + SURFACE_QUERY_BATCH] - closest, axis=1)
        )
    return np.concatenate(distances)


def _panel(mask: np.ndarray) -> Image.Image:
    values = np.where(mask, 255, 0).astype(np.uint8)
    return Image.fromarray(values, mode="L").convert("RGB")


def _overlay(before_hit: np.ndarray, after_hit: np.ndarray) -> Image.Image:
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    image[before_hit & ~after_hit] = (0, 220, 90)
    image[after_hit & ~before_hit] = (235, 0, 180)
    image[before_hit & after_hit] = (255, 255, 255)
    return Image.fromarray(image)


def _depth_difference(before: np.ndarray, after: np.ndarray, common: np.ndarray) -> Image.Image:
    difference = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    difference[common] = after[common] - before[common]
    scale = max(float(np.percentile(np.abs(difference[common]), 98)), 1e-6)
    amount = np.clip(np.abs(difference) / scale, 0, 1)
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    closer = common & (difference < 0)
    farther = common & (difference > 0)
    image[closer, 0] = 255
    image[closer, 1] = (180 * (1 - amount[closer])).astype(np.uint8)
    image[farther, 1] = 190
    image[farther, 2] = 255
    image[farther, 1] = (190 * (1 - amount[farther])).astype(np.uint8)
    within = common & (np.abs(difference) < 1e-5)
    image[within] = 255
    return Image.fromarray(image)


def compare(before_path: Path, after_path: Path, camera_path: Path, output_dir: Path, voxel: float):
    cameras = json.loads(camera_path.read_text(encoding="utf-8"))["views"]
    before_scene, before_vertices, before_faces, before_samples = _load_scene(before_path)
    after_scene, after_vertices, after_faces, after_samples = _load_scene(after_path)
    before_to_after = _surface_distances(after_scene, before_samples)
    after_to_before = _surface_distances(before_scene, after_samples)
    symmetric_surface_distances = np.concatenate((before_to_after, after_to_before))

    results = {
        "before": {
            "path": str(before_path),
            "vertex_count": before_vertices,
            "face_count": before_faces,
        },
        "after": {
            "path": str(after_path),
            "vertex_count": after_vertices,
            "face_count": after_faces,
        },
        "camera_source": str(camera_path),
        "camera": {"width": WIDTH, "height": HEIGHT, "vertical_fov_degrees": FOV_Y_DEGREES},
        "voxel_size": voxel,
        "acceptance_criteria": {"silhouette_iou_min": 0.99, "depth_p95_abs_error_max_m": voxel},
        "area_sampled_surface_distance": {
            "samples_per_mesh": SURFACE_SAMPLE_COUNT,
            "before_to_after_median_m": float(np.median(before_to_after)),
            "before_to_after_p95_m": float(np.percentile(before_to_after, 95)),
            "after_to_before_median_m": float(np.median(after_to_before)),
            "after_to_before_p95_m": float(np.percentile(after_to_before, 95)),
            "symmetric_median_m": float(np.median(symmetric_surface_distances)),
            "symmetric_p95_m": float(np.percentile(symmetric_surface_distances, 95)),
            "symmetric_fraction_within_one_voxel": float(
                np.mean(symmetric_surface_distances <= voxel)
            ),
        },
        "views": {},
    }
    panels = []
    for name in VIEW_NAMES:
        view = cameras[name]
        eye = np.asarray(view["eye"], dtype=np.float64)
        target = np.asarray(view["target"], dtype=np.float64)
        rays = _rays(eye, target)
        before_depth = _cast(before_scene, rays)
        after_depth = _cast(after_scene, rays)
        before_hit = np.isfinite(before_depth)
        after_hit = np.isfinite(after_depth)
        common = before_hit & after_hit
        union = before_hit | after_hit
        absolute_error = np.abs(before_depth[common] - after_depth[common])
        intersection_count = int(np.count_nonzero(common))
        union_count = int(np.count_nonzero(union))
        metrics = {
            "before_hit_pixels": int(np.count_nonzero(before_hit)),
            "after_hit_pixels": int(np.count_nonzero(after_hit)),
            "common_hit_pixels": intersection_count,
            "before_only_pixels": int(np.count_nonzero(before_hit & ~after_hit)),
            "after_only_pixels": int(np.count_nonzero(after_hit & ~before_hit)),
            "silhouette_iou": intersection_count / union_count if union_count else 1.0,
            "depth_abs_error_median": float(np.median(absolute_error))
            if len(absolute_error)
            else None,
            "depth_abs_error_p90": float(np.percentile(absolute_error, 90))
            if len(absolute_error)
            else None,
            "depth_abs_error_p95": float(np.percentile(absolute_error, 95))
            if len(absolute_error)
            else None,
            "fraction_common_within_one_voxel": float(np.mean(absolute_error <= voxel))
            if len(absolute_error)
            else None,
            "silhouette_pass": (intersection_count / union_count if union_count else 1.0) >= 0.99,
            "depth_p95_pass": bool(
                len(absolute_error) and np.percentile(absolute_error, 95) <= voxel
            ),
        }
        results["views"][name] = {"eye": eye.tolist(), "target": target.tolist(), **metrics}
        panels.append(
            (
                name,
                _panel(before_hit),
                _panel(after_hit),
                _overlay(before_hit, after_hit),
                _depth_difference(before_depth, after_depth, common),
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "quality_before_after.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    panel_width, panel_height = 384, 288
    label_height = 22
    row_height = panel_height + label_height
    labels = (
        "Before silhouette",
        "After silhouette",
        "Silhouette overlap",
        "Depth change (orange=closer)",
    )
    canvas = Image.new("RGB", (panel_width * 4, row_height * len(panels)), (25, 25, 25))
    draw = ImageDraw.Draw(canvas)
    for row, (name, *images) in enumerate(panels):
        y = row * row_height
        draw.text((8, y + 4), name, fill=(255, 255, 255))
        for column, (label, image) in enumerate(zip(labels, images, strict=True)):
            x = column * panel_width
            draw.text((x + 8, y + label_height + 3), label, fill=(220, 220, 220))
            canvas.paste(image.resize((panel_width, panel_height)), (x, y + label_height))
    image_path = output_dir / "quality_before_after.png"
    canvas.save(image_path)
    print(
        json.dumps(
            {"json": str(json_path), "image": str(image_path), "views": results["views"]},
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "camera_metrics", type=Path, help="JSON containing fixed view eye/target values"
    )
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--voxel-size", type=float, default=0.0390625)
    args = parser.parse_args()
    compare(args.before, args.after, args.camera_metrics, args.output_dir, args.voxel_size)


if __name__ == "__main__":
    main()

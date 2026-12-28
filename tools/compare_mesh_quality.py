#!/usr/bin/env python3
"""Compare two reconstructed meshes in fixed camera views using Open3D ray casts."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

from gs_tiled_depth.meshio import load_mesh, mesh_from_arrays, usd_scene_settings
from gs_tiled_depth.meshops import edge_topology_counts

WIDTH = 960
HEIGHT = 720
FOV_Y_DEGREES = 60.0
VIEW_NAMES = ("west_closeup", "central_closeup", "ground_closeup")
SURFACE_SAMPLE_COUNT = 100_000
SURFACE_QUERY_BATCH = 20_000
DEFAULT_VOXEL_SIZE = 0.0390625
BENCHMARK_VOXEL_SIZE = 0.1


def _load_scene(
    path: Path,
    meters_per_unit_override: float | None = None,
    check_self_intersection: bool = True,
) -> tuple[o3d.t.geometry.RaycastingScene, int, int, np.ndarray, np.ndarray, dict[str, Any]]:
    import trimesh

    mesh = load_mesh(path)
    unit_metadata = None
    if path.suffix.lower() in {".usd", ".usda", ".usdc"}:
        unit_metadata = usd_scene_settings(path).get("meters_per_unit")
    meters_per_unit = (
        meters_per_unit_override
        if meters_per_unit_override is not None
        else unit_metadata
        if unit_metadata is not None
        else 1.0
    )
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError("meters per unit must be a finite positive number")
    unit_source = (
        "explicit override"
        if meters_per_unit_override is not None
        else "USD metadata"
        if unit_metadata is not None
        else "default meters"
    )
    mesh.vertices = np.asarray(mesh.vertices) * meters_per_unit
    vertex_count = len(mesh.vertices)
    face_count = len(mesh.faces)
    surface_samples, sample_face_indices = trimesh.sample.sample_surface(
        mesh, SURFACE_SAMPLE_COUNT, seed=42
    )
    sample_normals = np.asarray(mesh.face_normals[sample_face_indices], dtype=np.float32)
    vertices = o3d.core.Tensor(
        np.ascontiguousarray(mesh.vertices, dtype=np.float32), dtype=o3d.core.Dtype.Float32
    )
    triangles = o3d.core.Tensor(
        np.ascontiguousarray(mesh.faces, dtype=np.uint32), dtype=o3d.core.Dtype.UInt32
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(vertices, triangles)
    intersection_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
    )
    topology = edge_topology_counts(mesh.faces, vertex_count)
    return (
        scene,
        vertex_count,
        face_count,
        surface_samples,
        sample_normals,
        {
            "meters_per_unit": float(meters_per_unit),
            "source": unit_source,
            "boundary_edges": topology["boundary_edges"],
            "non_manifold_edges": topology["non_manifold_edges"],
            "self_intersecting": (
                bool(intersection_mesh.is_self_intersecting()) if check_self_intersection else None
            ),
        },
    )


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


def _surface_measurements(
    scene: o3d.t.geometry.RaycastingScene, samples: np.ndarray, sample_normals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    distances = []
    normal_errors = []
    for start in range(0, len(samples), SURFACE_QUERY_BATCH):
        stop = min(start + SURFACE_QUERY_BATCH, len(samples))
        query = o3d.core.Tensor(
            np.ascontiguousarray(samples[start:stop], dtype=np.float32),
            dtype=o3d.core.Dtype.Float32,
        )
        closest = scene.compute_closest_points(query)
        points = closest["points"].numpy()
        normals = closest["primitive_normals"].numpy()
        distances.append(np.linalg.norm(samples[start:stop] - points, axis=1))
        normal_dot = np.abs(np.sum(sample_normals[start:stop] * normals, axis=1))
        normal_errors.append(np.degrees(np.arccos(np.clip(normal_dot, 0.0, 1.0))))
    return np.concatenate(distances), np.concatenate(normal_errors)


def _percentiles(values: np.ndarray, prefix: str, suffix: str) -> dict[str, float | None]:
    if not len(values):
        return {
            f"{prefix}_median_{suffix}": None,
            f"{prefix}_p95_{suffix}": None,
            f"{prefix}_p99_{suffix}": None,
        }
    return {
        f"{prefix}_median_{suffix}": float(np.percentile(values, 50)),
        f"{prefix}_p95_{suffix}": float(np.percentile(values, 95)),
        f"{prefix}_p99_{suffix}": float(np.percentile(values, 99)),
    }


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
    scale = (
        max(float(np.percentile(np.abs(difference[common]), 98)), 1e-6) if np.any(common) else 1.0
    )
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


def compare(
    before_path: Path,
    after_path: Path,
    camera_path: Path,
    output_dir: Path,
    voxel: float,
    meters_per_unit: float | None = None,
    check_self_intersection: bool = True,
):
    if not math.isfinite(voxel) or voxel <= 0:
        raise ValueError("voxel size must be a finite positive number")
    if meters_per_unit is not None and (not math.isfinite(meters_per_unit) or meters_per_unit <= 0):
        raise ValueError("meters per unit must be a finite positive number")
    cameras = json.loads(camera_path.read_text(encoding="utf-8"))["views"]
    (
        before_scene,
        before_vertices,
        before_faces,
        before_samples,
        before_sample_normals,
        before_topology,
    ) = _load_scene(before_path, meters_per_unit, check_self_intersection)
    (
        after_scene,
        after_vertices,
        after_faces,
        after_samples,
        after_sample_normals,
        after_topology,
    ) = _load_scene(after_path, meters_per_unit, check_self_intersection)
    before_to_after, before_normal_errors = _surface_measurements(
        after_scene, before_samples, before_sample_normals
    )
    after_to_before, after_normal_errors = _surface_measurements(
        before_scene, after_samples, after_sample_normals
    )
    symmetric_surface_distances = np.concatenate((before_to_after, after_to_before))
    symmetric_normal_errors = np.concatenate((before_normal_errors, after_normal_errors))
    before_scale = before_topology["meters_per_unit"]
    after_scale = after_topology["meters_per_unit"]
    voxel_meters = voxel * before_scale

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
        "units": {
            "coordinate_unit": "meters",
            "before_meters_per_unit": before_scale,
            "before_unit_source": before_topology["source"],
            "after_meters_per_unit": after_scale,
            "after_unit_source": after_topology["source"],
            "camera_coordinates_unit": "before mesh input units",
            "voxel_size_input_unit": "before mesh input units",
        },
        "voxel_size": voxel,
        "voxel_size_m": voxel_meters,
        "acceptance_criteria": {
            "silhouette_iou_min": 0.99,
            "depth_p95_abs_error_max_m": voxel_meters,
            "surface_distance_p95_max_m": 0.5 * voxel_meters,
        },
        "area_sampled_surface_distance": {
            "samples_per_mesh": SURFACE_SAMPLE_COUNT,
            "seed": 42,
            **_percentiles(before_to_after, "before_to_after", "m"),
            **_percentiles(after_to_before, "after_to_before", "m"),
            **_percentiles(symmetric_surface_distances, "symmetric", "m"),
            "symmetric_fraction_within_one_voxel": float(
                np.mean(symmetric_surface_distances <= voxel_meters)
            ),
        },
        "normal_error": _percentiles(symmetric_normal_errors, "symmetric_angle", "degrees"),
        "topology": {
            "self_intersection_checked": check_self_intersection,
            "before": {
                key: before_topology[key]
                for key in ("boundary_edges", "non_manifold_edges", "self_intersecting")
            },
            "after": {
                key: after_topology[key]
                for key in ("boundary_edges", "non_manifold_edges", "self_intersecting")
            },
            "final_face_count": after_faces,
        },
        "views": {},
    }
    panels = []
    for name in VIEW_NAMES:
        view = cameras[name]
        eye = np.asarray(view["eye"], dtype=np.float64) * before_scale
        target = np.asarray(view["target"], dtype=np.float64) * before_scale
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
            "fraction_common_within_one_voxel": float(np.mean(absolute_error <= voxel_meters))
            if len(absolute_error)
            else None,
            "silhouette_pass": (intersection_count / union_count if union_count else 1.0) >= 0.99,
            "depth_p95_pass": bool(
                len(absolute_error) and np.percentile(absolute_error, 95) <= voxel_meters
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


def _planar_grid(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    spacing: float,
    gap: tuple[float, float, float, float] | None = None,
):
    xs = np.arange(x_min, x_max + spacing * 0.5, spacing)
    ys = np.arange(y_min, y_max + spacing * 0.5, spacing)
    vertices = np.asarray([(x, y, 0.0) for y in ys for x in xs], dtype=np.float64)
    faces = []
    for row in range(len(ys) - 1):
        for column in range(len(xs) - 1):
            center_x = (xs[column] + xs[column + 1]) * 0.5
            center_y = (ys[row] + ys[row + 1]) * 0.5
            if gap is not None and gap[0] <= center_x <= gap[1] and gap[2] <= center_y <= gap[3]:
                continue
            lower_left = row * len(xs) + column
            lower_right = lower_left + 1
            upper_left = lower_left + len(xs)
            upper_right = upper_left + 1
            faces.extend(
                ((lower_left, lower_right, upper_right), (lower_left, upper_right, upper_left))
            )
    return mesh_from_arrays(vertices, np.asarray(faces, dtype=np.int64))


def _benchmark_stairs(last_height: float):
    import trimesh

    steps = []
    heights = (0.2, 0.4, 0.6, last_height)
    for index, height in enumerate(heights):
        step = trimesh.creation.box(extents=(0.25, 0.6, height))
        step.apply_translation((0.925 + 0.25 * index, 0.8, height * 0.5))
        steps.append(step)
    return trimesh.util.concatenate(steps)


def _benchmark_parts():
    import trimesh

    floor = _planar_grid(0.0, 4.0, 0.0, 3.0, BENCHMARK_VOXEL_SIZE)
    stairs = _benchmark_stairs(0.8)
    column = trimesh.creation.box(extents=(0.08, 0.08, 0.7))
    column.apply_translation((3.0, 1.5, 0.35))
    return floor, stairs, column


def _sample_region(
    mesh, sample_count: int, bounds: tuple[tuple[float, ...], tuple[float, ...]] | None = None
):
    import trimesh

    face_weights = np.array(mesh.area_faces, dtype=np.float64, copy=True)
    if bounds is not None:
        centers = np.asarray(mesh.triangles_center)
        minimum, maximum = (np.asarray(bound, dtype=np.float64) for bound in bounds)
        inside = np.all((centers >= minimum) & (centers <= maximum), axis=1)
        face_weights *= inside
    if not np.any(face_weights):
        raise ValueError("synthetic benchmark region contains no faces")
    points, face_indices = trimesh.sample.sample_surface(
        mesh, sample_count, face_weight=face_weights, seed=42
    )
    return points.astype(np.float32), np.asarray(mesh.face_normals[face_indices], dtype=np.float32)


def _region_metrics(reference_mesh, candidate_scene, sample_count: int, voxel_size: float):
    points, normals = _sample_region(reference_mesh, sample_count)
    distances, normal_errors = _surface_measurements(candidate_scene, points, normals)
    return {
        **_percentiles(distances, "distance", "m"),
        **_percentiles(normal_errors, "normal_error", "degrees"),
        "feature_retention_fraction_within_half_voxel": float(
            np.mean(distances <= voxel_size * 0.5)
        ),
    }


def _boundary_edge_length(mesh, bounds: tuple[tuple[float, ...], tuple[float, ...]]) -> float:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges.sort(axis=1)
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = unique_edges[counts == 1]
    if not len(boundary_edges):
        return 0.0
    endpoints = np.asarray(mesh.vertices, dtype=np.float64)[boundary_edges]
    midpoints = endpoints.mean(axis=1)
    minimum, maximum = (np.asarray(bound, dtype=np.float64) for bound in bounds)
    inside = np.all((midpoints >= minimum) & (midpoints <= maximum), axis=1)
    return float(np.linalg.norm(endpoints[:, 1] - endpoints[:, 0], axis=1)[inside].sum())


def _scene_for_mesh(mesh) -> o3d.t.geometry.RaycastingScene:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32), dtype=o3d.core.Dtype.Float32),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32), dtype=o3d.core.Dtype.UInt32),
    )
    return scene


def _ray_segment_depth(scene: o3d.t.geometry.RaycastingScene, start, end) -> float | None:
    origin = np.asarray(start, dtype=np.float32)
    offset = np.asarray(end, dtype=np.float32) - origin
    length = float(np.linalg.norm(offset))
    direction = offset / length
    rays = np.concatenate((origin, direction)).reshape(1, 6)
    hit = float(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()[0])
    return hit if math.isfinite(hit) and hit <= length else None


def _sweep_clearance(
    scene: o3d.t.geometry.RaycastingScene,
    start,
    end,
    radius: float,
    axis_length: float = 0.0,
) -> float:
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    path_length = float(np.linalg.norm(end - start))
    spacing = radius * 0.5
    path_count = max(2, math.ceil(path_length / spacing) + 1)
    axis_count = max(1, math.ceil(axis_length / spacing) + 1)
    path_centers = np.linspace(start, end, path_count)
    axis_offsets = (
        np.linspace(-axis_length * 0.5, axis_length * 0.5, axis_count)
        if axis_count > 1
        else np.zeros(1)
    )
    query_points = (
        path_centers[:, None, :]
        + np.column_stack((np.zeros(axis_count), np.zeros(axis_count), axis_offsets))[None, :, :]
    )
    points = np.ascontiguousarray(query_points.reshape(-1, 3), dtype=np.float32)
    minimum_distance = math.inf
    for batch_start in range(0, len(points), SURFACE_QUERY_BATCH):
        batch = o3d.core.Tensor(points[batch_start : batch_start + SURFACE_QUERY_BATCH])
        closest = scene.compute_closest_points(batch)["points"].numpy()
        batch_distances = np.linalg.norm(
            points[batch_start : batch_start + SURFACE_QUERY_BATCH] - closest, axis=1
        )
        minimum_distance = min(minimum_distance, float(batch_distances.min()))
    return minimum_distance - radius


def run_benchmark(output_dir: Path, sample_count: int = 10_000) -> dict[str, Any]:
    import trimesh

    if sample_count <= 0:
        raise ValueError("samples per feature must be a positive integer")

    floor, stairs, column = _benchmark_parts()
    reference = trimesh.util.concatenate((floor, stairs, column))
    candidates = {
        "reference": reference,
        "missing_column": trimesh.util.concatenate((floor, stairs)),
        "collapsed_stair": trimesh.util.concatenate((floor, _benchmark_stairs(0.2), column)),
        "cracked_seam": trimesh.util.concatenate(
            (
                _planar_grid(0.0, 4.0, 0.0, 3.0, BENCHMARK_VOXEL_SIZE, (1.9, 2.1, 0.5, 2.5)),
                stairs,
                column,
            )
        ),
    }
    protrusion = trimesh.creation.box(extents=(0.2, 0.3, 0.5))
    protrusion.apply_translation((2.0, 2.4, 0.25))
    candidates["protrusion"] = trimesh.util.concatenate((floor, stairs, column, protrusion))

    column_region = column
    stair_region = stairs
    seam_region = floor
    seam_bounds = ((1.8, 0.4, -0.01), (2.2, 2.6, 0.01))
    metrics: dict[str, Any] = {}
    scenes = {name: _scene_for_mesh(mesh) for name, mesh in candidates.items()}
    for name, candidate in candidates.items():
        candidate_metrics: dict[str, Any] = {
            "final_face_count": int(len(candidate.faces)),
            "topology": edge_topology_counts(candidate.faces, len(candidate.vertices)),
            "column": _region_metrics(
                column_region, scenes[name], sample_count, BENCHMARK_VOXEL_SIZE
            ),
            "stairs": _region_metrics(
                stair_region, scenes[name], sample_count, BENCHMARK_VOXEL_SIZE
            ),
        }
        seam_points, seam_normals = _sample_region(seam_region, sample_count, seam_bounds)
        seam_distances, seam_normal_errors = _surface_measurements(
            scenes[name], seam_points, seam_normals
        )
        candidate_metrics["seam"] = {
            **_percentiles(seam_distances, "distance", "m"),
            **_percentiles(seam_normal_errors, "normal_error", "degrees"),
            "feature_retention_fraction_within_half_voxel": float(
                np.mean(seam_distances <= BENCHMARK_VOXEL_SIZE * 0.5)
            ),
            "boundary_length_m": _boundary_edge_length(candidate, seam_bounds),
        }
        metrics[name] = candidate_metrics

    pillar_depths = {
        name: _ray_segment_depth(scene, (3.0, 1.5, 1.2), (3.0, 1.5, -0.1))
        for name, scene in scenes.items()
    }
    stair_depths = {
        name: _ray_segment_depth(scene, (1.675, 0.8, 1.2), (1.675, 0.8, -0.1))
        for name, scene in scenes.items()
    }
    sphere_clearances = {
        name: _sweep_clearance(scene, (2.0, 1.5, 1.0), (2.0, 1.5, -0.5), 0.05)
        for name, scene in scenes.items()
    }
    capsule_clearances = {
        name: _sweep_clearance(scene, (0.5, 2.4, 0.25), (3.5, 2.4, 0.25), 0.05, 0.2)
        for name, scene in scenes.items()
    }
    acceptance_criteria = {
        "feature_retention_fraction_max_for_degraded_cases": 0.9,
        "ray_depth_change_min_m": 0.3,
        "crack_boundary_length_min_m": 1.0,
    }
    probe_conditions = {
        "column_ray": {"start_m": [3.0, 1.5, 1.2], "end_m": [3.0, 1.5, -0.1]},
        "stair_ray": {"start_m": [1.675, 0.8, 1.2], "end_m": [1.675, 0.8, -0.1]},
        "sphere_sweep": {
            "start_m": [2.0, 1.5, 1.0],
            "end_m": [2.0, 1.5, -0.5],
            "radius_m": 0.05,
        },
        "capsule_sweep": {
            "start_m": [0.5, 2.4, 0.25],
            "end_m": [3.5, 2.4, 0.25],
            "radius_m": 0.05,
            "axis_length_m": 0.2,
            "axis_direction": "z",
        },
        "feature_retention_distance_m": BENCHMARK_VOXEL_SIZE * 0.5,
    }
    output = {
        "units": "meters",
        "voxel_size_m": BENCHMARK_VOXEL_SIZE,
        "sampling": {"samples_per_feature": sample_count, "seed": 42},
        "probe_conditions": probe_conditions,
        "acceptance_criteria": acceptance_criteria,
        "regions": metrics,
        "collision_probes": {
            "column_ray_depth_m": pillar_depths,
            "stair_ray_depth_m": stair_depths,
            "sphere_sweep_clearance_m": sphere_clearances,
            "capsule_sweep_clearance_m": capsule_clearances,
        },
    }
    output["passed"] = bool(
        metrics["reference"]["column"]["feature_retention_fraction_within_half_voxel"] >= 0.99
        and metrics["missing_column"]["column"]["feature_retention_fraction_within_half_voxel"]
        < acceptance_criteria["feature_retention_fraction_max_for_degraded_cases"]
        and abs(float(pillar_depths["missing_column"]) - float(pillar_depths["reference"]))
        > acceptance_criteria["ray_depth_change_min_m"]
        and metrics["collapsed_stair"]["stairs"]["feature_retention_fraction_within_half_voxel"]
        < acceptance_criteria["feature_retention_fraction_max_for_degraded_cases"]
        and abs(float(stair_depths["collapsed_stair"]) - float(stair_depths["reference"]))
        > acceptance_criteria["ray_depth_change_min_m"]
        and metrics["cracked_seam"]["seam"]["feature_retention_fraction_within_half_voxel"]
        < acceptance_criteria["feature_retention_fraction_max_for_degraded_cases"]
        and metrics["cracked_seam"]["seam"]["boundary_length_m"]
        > acceptance_criteria["crack_boundary_length_min_m"]
        and sphere_clearances["reference"] <= 0.0
        and sphere_clearances["cracked_seam"] > 0.0
        and capsule_clearances["reference"] > 0.0
        and capsule_clearances["protrusion"] <= 0.0
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "quality_benchmark.json"
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"report": str(output_path), "passed": output["passed"]}, indent=2))
    return output


def main(argv: list[str] | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] == "benchmark":
        parser = argparse.ArgumentParser(description="Run the synthetic collider quality benchmark")
        parser.add_argument("output_dir", type=Path)
        parser.add_argument("--samples-per-feature", type=int, default=10_000)
        args = parser.parse_args(arguments[1:])
        result = run_benchmark(args.output_dir, args.samples_per_feature)
        if not result["passed"]:
            raise SystemExit("Synthetic mesh quality benchmark failed")
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "camera_metrics", type=Path, help="JSON containing fixed view eye/target values"
    )
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--voxel-size", type=float, default=DEFAULT_VOXEL_SIZE)
    parser.add_argument("--meters-per-unit", type=float)
    parser.add_argument(
        "--skip-self-intersection-check",
        action="store_true",
        help="Skip the potentially expensive triangle self-intersection check",
    )
    args = parser.parse_args(arguments)
    compare(
        args.before,
        args.after,
        args.camera_metrics,
        args.output_dir,
        args.voxel_size,
        args.meters_per_unit,
        check_self_intersection=not args.skip_self_intersection_check,
    )


if __name__ == "__main__":
    main()

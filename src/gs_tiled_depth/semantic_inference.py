"""Opt-in post-TSDF semantic segmentation, multiview aggregation, and sidecar caching."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import torch
import trimesh
from scipy.spatial import cKDTree

from .console import Progress
from .console import log as log_message
from .gaussian_geometry import _activated_opacity, _transformed_quaternions
from .plyio import read_gaussian_ply
from .virtual_depth import _camera_matrices, _gsplat_first_use, _valid_depth

CLASS_NAMES = ("unknown", "floor_ground", "wall_ceiling", "stairs", "obstacle")
UNKNOWN_ID = 0
FLOOR_ID = 1
WALL_ID = 2
STAIRS_ID = 3
OBSTACLE_ID = 4

_UNKNOWN_TOKENS = {"sky", "water", "sea", "river", "lake", "waterfall", "clouds", "fog", "void"}
_STAIRS_TOKENS = {"stairs", "stairway", "staircase", "step", "steps", "escalator"}
_FLOOR_EXACT_OR_TOKENS = {
    "floor",
    "flooring",
    "road",
    "route",
    "pavement",
    "sidewalk",
    "dirt",
    "ground",
    "earth",
    "grass",
    "gravel",
    "playingfield",
    "rug",
    "carpet",
    "mat",
    "path",
    "runway",
    "sand",
    "field",
    "snow",
    "land",
    "floor-wood",
    "floor-other-merged",
    "pavement-merged",
    "dirt-merged",
    "grass-merged",
    "rug-merged",
    "platform",
    "court",
    "railroad",
}
_FLOOR_EXCLUDE = {"lamp", "mirror", "flower", "pot", "door", "matress", "mattress", "clock", "vase"}
_WALL_TOKENS = {
    "wall",
    "ceiling",
    "building",
    "house",
    "roof",
    "bridge",
    "fence",
    "railing",
    "banister",
    "column",
    "pillar",
    "window",
    "windowpane",
    "door",
    "skyscraper",
    "hovel",
    "tower",
    "booth",
    "awning",
    "curtain",
    "blind",
    "glass",
    "mirror",
    "gate",
    "arch",
    "cabinet",
    "wardrobe",
    "partition",
    "wall-brick",
    "wall-stone",
    "wall-tile",
    "wall-wood",
    "wall-other-merged",
    "ceiling-merged",
    "building-other-merged",
    "fence-merged",
}


def map_label_to_coarse(label: str) -> int:
    """Map a fine COCO Panoptic or ADE20K class label to a coarse collision class."""
    normalized = label.strip().lower()
    aliases = [part.strip() for part in normalized.split(",")]
    for alias in aliases:
        tokens = set(re.split(r"[\s\-_/]+", alias))
        if alias in _UNKNOWN_TOKENS or tokens & _UNKNOWN_TOKENS:
            if (
                alias in _UNKNOWN_TOKENS
                or ("water" in tokens and "can" not in tokens and "bottle" not in tokens)
                or "sky" in tokens
            ):
                return UNKNOWN_ID
        if alias in _STAIRS_TOKENS or tokens & _STAIRS_TOKENS:
            if "door" not in tokens:
                return STAIRS_ID
    for alias in aliases:
        tokens = set(re.split(r"[\s\-_/]+", alias))
        if alias in _FLOOR_EXACT_OR_TOKENS:
            return FLOOR_ID
        if (tokens & _FLOOR_EXACT_OR_TOKENS) and not (tokens & _FLOOR_EXCLUDE):
            if (
                "floor" in tokens
                or "road" in tokens
                or "sidewalk" in tokens
                or "pavement" in tokens
            ):
                return FLOOR_ID
            if (
                "dirt" in tokens
                or "grass" in tokens
                or "gravel" in tokens
                or "rug" in tokens
                or "carpet" in tokens
            ):
                return FLOOR_ID
            if "ground" in tokens and "playground" not in tokens:
                return FLOOR_ID
            if "earth" in tokens and "earthenware" not in tokens:
                return FLOOR_ID
            if "sand" in tokens and "sandwich" not in tokens:
                return FLOOR_ID
            if "path" in tokens or "runway" in tokens or "field" in tokens:
                return FLOOR_ID
    for alias in aliases:
        tokens = set(re.split(r"[\s\-_/]+", alias))
        if alias in _WALL_TOKENS or tokens & {
            "wall",
            "ceiling",
            "building",
            "house",
            "roof",
            "bridge",
            "fence",
            "railing",
            "column",
            "pillar",
            "window",
            "windowpane",
            "door",
            "skyscraper",
            "tower",
            "curtain",
            "blind",
        }:
            if tokens & {
                "cabinet",
                "wardrobe",
                "shelf",
                "bookcase",
                "desk",
                "table",
                "chair",
                "bed",
                "sofa",
                "counter",
            }:
                return OBSTACLE_ID
            return WALL_ID
    return OBSTACLE_ID


def build_coarse_mapping(id2label: dict[int, str]) -> tuple[np.ndarray, dict[str, list[str]]]:
    """Build a lookup table mapping fine model class IDs to coarse class IDs."""
    num_classes = max(int(k) for k in id2label) + 1
    lut = np.full(num_classes, UNKNOWN_ID, dtype=np.int32)
    grouped: dict[str, list[str]] = {name: [] for name in CLASS_NAMES}
    for idx, label in sorted((int(k), v) for k, v in id2label.items()):
        coarse = map_label_to_coarse(label)
        lut[idx] = coarse
        grouped[CLASS_NAMES[coarse]].append(f"{idx}:{label}")
    return lut, grouped


def _import_semantic_dependencies():
    try:
        import safetensors  # noqa: F401
        from PIL import Image
        from transformers import AutoImageProcessor, EomtForUniversalSegmentation
    except ImportError as exc:
        raise RuntimeError(
            "Semantic postprocessing dependencies are missing. "
            "Install project dependencies with: uv sync --locked"
        ) from exc
    return AutoImageProcessor, EomtForUniversalSegmentation, Image


def _source_to_normalized(points_src: np.ndarray, context: dict[str, Any]) -> np.ndarray:
    return (
        points_src @ context["coordinate_transform"].T - context["normalization_center"]
    ) * context["normalization_scale"]


def _normalized_to_source(points_norm: np.ndarray, context: dict[str, Any]) -> np.ndarray:
    return (
        points_norm / context["normalization_scale"] + context["normalization_center"]
    ) @ context["coordinate_transform"]


def _depth_edge_weight(
    depth: np.ndarray, valid: np.ndarray, voxel_norm: float, rel_thresh: float, vox_thresh: float
) -> np.ndarray:
    """Suppress pixels adjacent to sharp foreground/background depth jumps."""
    if not np.any(valid):
        return np.zeros_like(depth, dtype=np.float32)
    d = np.where(valid, depth, np.nan)
    h, w = depth.shape
    max_jump = np.zeros_like(depth, dtype=np.float32)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        shifted = np.full_like(d, np.nan)
        ys_dst = slice(max(0, dy), h + min(0, dy))
        xs_dst = slice(max(0, dx), w + min(0, dx))
        ys_src = slice(max(0, -dy), h + min(0, -dy))
        xs_src = slice(max(0, -dx), w + min(0, -dx))
        shifted[ys_dst, xs_dst] = d[ys_src, xs_src]
        diff = np.abs(d - shifted)
        diff = np.where(np.isfinite(diff), diff, 0.0)
        max_jump = np.maximum(max_jump, diff)
    thresh = np.maximum(vox_thresh * voxel_norm, rel_thresh * np.maximum(depth, 0.0))
    return (valid & (max_jump <= thresh)).astype(np.float32)


def _estimate_camera_normals(
    depth: np.ndarray, intrinsic: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Estimate unit surface normals in camera space pointing toward the camera."""
    h, w = depth.shape
    u = np.arange(w, dtype=np.float32)[None, :] + 0.5
    v = np.arange(h, dtype=np.float32)[:, None] + 0.5
    fx, fy, cx, cy = (
        float(intrinsic[0, 0]),
        float(intrinsic[1, 1]),
        float(intrinsic[0, 2]),
        float(intrinsic[1, 2]),
    )
    z = np.where(valid, depth, np.nan)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    pts = np.stack((x, y, z), axis=-1)

    dx = np.zeros_like(pts)
    dy = np.zeros_like(pts)
    dx[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    dy[1:-1, :] = pts[2:, :] - pts[:-2, :]
    n = np.cross(dy, dx)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = np.isfinite(length[..., 0]) & (length[..., 0] > 1e-8)
    normals = np.zeros_like(pts, dtype=np.float32)
    normals[ok] = n[ok] / length[ok]
    view_dir = -pts
    vlen = np.linalg.norm(view_dir, axis=-1, keepdims=True)
    vok = np.isfinite(vlen[..., 0]) & (vlen[..., 0] > 1e-8)
    flip = np.zeros((h, w), dtype=bool)
    flip[ok & vok] = np.sum(normals[ok & vok] * view_dir[ok & vok], axis=-1) < 0
    normals[flip] *= -1.0
    return normals


def _select_fps_indices(points: np.ndarray, max_count: int) -> list[int]:
    """Deterministically pick well-spaced points using greedy farthest-point sampling."""
    n = len(points)
    if n <= max_count:
        return list(range(n))
    selected = [0]
    min_dists = np.linalg.norm(points - points[0], axis=1)
    while len(selected) < max_count:
        nxt = int(np.argmax(min_dists))
        selected.append(nxt)
        min_dists = np.minimum(min_dists, np.linalg.norm(points - points[nxt], axis=1))
    return selected


_FACE_BATCH_SIZE = 500_000


def _iter_face_geometry(
    vertices: np.ndarray,
    faces: np.ndarray,
    batch_size: int = _FACE_BATCH_SIZE,
):
    """Yield (start, end, centroids_f64, normals_f64) per batch without full mesh copies."""
    n_faces = len(faces)
    step = max(1, int(batch_size))
    for start in range(0, n_faces, step):
        end = min(start + step, n_faces)
        f_batch = faces[start:end]
        v0 = np.asarray(vertices[f_batch[:, 0]], dtype=np.float64)
        v1 = np.asarray(vertices[f_batch[:, 1]], dtype=np.float64)
        v2 = np.asarray(vertices[f_batch[:, 2]], dtype=np.float64)
        centroids = (v0 + v1 + v2) / 3.0
        cross = np.cross(v1 - v0, v2 - v0)
        lengths = np.linalg.norm(cross, axis=1, keepdims=True)
        normals = np.divide(
            cross,
            lengths,
            out=np.zeros_like(cross),
            where=lengths > 1e-12,
        )
        yield start, end, centroids, normals


def _occupied_surface_cells(
    mesh: trimesh.Trimesh,
    source_origin: np.ndarray,
    context: dict[str, Any],
    *,
    region_size: float = 16.0,
    min_faces: int = 20,
    max_camera_height_frac: float = 0.78,
    progress: Progress | None = None,
) -> list[dict[str, Any]]:
    """Find occupied horizontal scene cells for region-scaled semantic camera placement."""
    if not len(mesh.faces):
        return []
    origin = np.asarray(source_origin, dtype=np.float64)
    bounds = np.asarray(mesh.bounds, dtype=np.float64) + origin
    up_idx = 1 if context["up_axis"] == "Y" else 2
    horiz_idx = [i for i in range(3) if i != up_idx]
    units_per_meter = 1.0 / float(context.get("meters_per_unit", 1.0))
    region_size_units = region_size * units_per_meter
    span = float(np.max(bounds[1, horiz_idx] - bounds[0, horiz_idx]))
    if span <= 24.0 * units_per_meter:
        return []

    cell_points: dict[tuple[int, int], list[np.ndarray]] = {}
    upward_count = 0
    for start, _, centroids, normals in _iter_face_geometry(mesh.vertices, mesh.faces):
        if progress is not None:
            progress.update(start, len(mesh.faces), detail="finding occupied regions by face")
        upward = normals[:, up_idx] >= 0.7
        if not np.any(upward):
            continue
        c_src = centroids[upward] + origin
        upward_count += len(c_src)
        bins = np.floor(c_src[:, horiz_idx] / region_size_units).astype(np.int64)
        c_norm = _source_to_normalized(c_src, context).astype(np.float32)
        unique_bins, inv = np.unique(bins, axis=0, return_inverse=True)
        inv = inv.ravel()
        for idx, b in enumerate(unique_bins):
            key = (int(b[0]), int(b[1]))
            cell_points.setdefault(key, []).append(c_norm[inv == idx])

    if upward_count < min_faces:
        return []

    meter_scale = float(context["normalization_scale"]) * units_per_meter
    cells: list[dict[str, Any]] = []
    for key in sorted(cell_points):
        chunks = cell_points[key]
        if sum(len(chunk) for chunk in chunks) < min_faces:
            continue
        c_norm = np.concatenate(chunks, axis=0).astype(np.float64, copy=False)
        pmin, pmax = c_norm.min(axis=0), c_norm.max(axis=0)
        z_low = float(np.percentile(c_norm[:, 2], 15)) + 0.35 * meter_scale
        z_high = float(np.percentile(c_norm[:, 2], 90))
        z_max_cam = float(pmin[2]) + max_camera_height_frac * max(
            z_high - float(pmin[2]), meter_scale
        )
        z_max_cam = max(z_max_cam, z_low + 0.5 * meter_scale)
        cx = float(0.5 * (pmin[0] + pmax[0]))
        cy = float(0.5 * (pmin[1] + pmax[1]))
        cells.append(
            {
                "bin": np.asarray(key, dtype=np.int64),
                "center_xy": np.asarray((cx, cy), dtype=np.float64),
                "target": np.asarray((cx, cy, z_low), dtype=np.float64),
                "z_max_cam": z_max_cam,
            }
        )
    return cells


def _auto_surface_cameras(
    points_norm: np.ndarray,
    core_lower: np.ndarray,
    core_upper: np.ndarray,
    context: dict[str, Any],
    count: int,
    resolution: tuple[int, int],
    fov_degrees: float,
    max_camera_height_frac: float = 0.78,
    occupied_cells: list[dict[str, Any]] | None = None,
    region_size: float = 16.0,
):
    """Place oblique cameras covering the scene/region core with ceiling-height clamping."""
    units_per_meter = 1.0 / float(context.get("meters_per_unit", 1.0))
    scale = float(context["normalization_scale"])
    meter_scale = scale * units_per_meter
    pmin, pmax = points_norm.min(axis=0), points_norm.max(axis=0)
    diag = float(np.linalg.norm(pmax - pmin))
    height = int(resolution[1])
    focal = height / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))

    if occupied_cells and len(occupied_cells) > 1:
        centers = np.asarray([c["center_xy"] for c in occupied_cells], dtype=np.float64)
        sel_idx = _select_fps_indices(centers, 24)
        chosen_cells = [occupied_cells[i] for i in sel_idx]
        views_per_cell = 4
        radius = max(region_size * 0.55, 6.0) * meter_scale
        elev = math.radians(28.0)
        cameras = []
        for ci, cell in enumerate(chosen_cells):
            target = cell["target"]
            z_max_cam = float(cell["z_max_cam"])
            az_offset = math.radians(45.0) if (ci % 2) else 0.0
            for k in range(views_per_cell):
                az = az_offset + 2.0 * math.pi * k / views_per_cell
                cam_pos = target + np.asarray(
                    (
                        radius * math.cos(elev) * math.cos(az),
                        radius * math.cos(elev) * math.sin(az),
                        radius * math.sin(elev),
                    ),
                    dtype=np.float64,
                )
                cam_pos[2] = min(cam_pos[2], z_max_cam)
                cameras.append(_camera_matrices(cam_pos, target))
        near = max(0.1 * meter_scale, 1e-4)
        far = max(diag * 2.0, radius * 4.0)
        return cameras, focal, near, far

    core_lo = np.maximum(pmin, core_lower)
    core_hi = np.minimum(pmax, core_upper)
    if np.any(core_hi <= core_lo):
        core_lo, core_hi = pmin, pmax

    in_core = np.all((points_norm >= core_lo) & (points_norm <= core_hi), axis=1)
    sample_z = points_norm[in_core, 2] if np.count_nonzero(in_core) >= 100 else points_norm[:, 2]
    z_low = float(np.percentile(sample_z, 15)) + 0.35 * meter_scale
    z_high = float(np.percentile(sample_z, 90))
    z_max_cam = float(core_lo[2]) + max_camera_height_frac * max(
        z_high - float(core_lo[2]), meter_scale
    )
    z_max_cam = max(z_max_cam, z_low + 0.5 * meter_scale)
    cx, cy = float((core_lo[0] + core_hi[0]) / 2.0), float((core_lo[1] + core_hi[1]) / 2.0)
    dx, dy = float(core_hi[0] - core_lo[0]), float(core_hi[1] - core_lo[1])
    span_m = max(dx, dy) / meter_scale
    target = np.asarray((cx, cy, z_low), dtype=np.float64)

    total = max(12, count)
    n_quad_each = 2
    n_quad = 4 * n_quad_each
    n_rings = max(8, total - n_quad)
    n_inner = n_rings // 2
    n_outer = n_rings - n_inner

    r_inner = max(span_m * 0.45, 3.5) * meter_scale
    r_outer = max(span_m * 0.70, 5.2) * meter_scale
    r_quad = max(span_m * 0.35, 2.8) * meter_scale

    def _clamped_cam(pos: np.ndarray, look_at: np.ndarray):
        cam_pos = pos.copy()
        cam_pos[2] = min(cam_pos[2], z_max_cam)
        return _camera_matrices(cam_pos, look_at)

    cameras = []
    for ring_idx, (n_ring, radius, elev_deg) in enumerate(
        ((n_inner, r_inner, 22.0), (n_outer, r_outer, 40.0))
    ):
        elev = math.radians(elev_deg)
        for i in range(n_ring):
            az = 2.0 * math.pi * (i + 0.5 * ring_idx) / n_ring
            offset = np.asarray(
                (
                    radius * math.cos(elev) * math.cos(az),
                    radius * math.cos(elev) * math.sin(az),
                    radius * math.sin(elev),
                ),
                dtype=np.float64,
            )
            cameras.append(_clamped_cam(target + offset, target))

    elev_q = math.radians(28.0)
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        q_target = np.asarray((cx + sx * 0.25 * dx, cy + sy * 0.25 * dy, z_low), dtype=np.float64)
        base_az = math.atan2(-sy, -sx)
        for j in range(n_quad_each):
            az = base_az + (j - 0.5) * math.radians(60.0)
            offset = np.asarray(
                (
                    r_quad * math.cos(elev_q) * math.cos(az),
                    r_quad * math.cos(elev_q) * math.sin(az),
                    r_quad * math.sin(elev_q),
                ),
                dtype=np.float64,
            )
            cameras.append(_clamped_cam(q_target + offset, q_target))

    near = max(0.1 * meter_scale, 1e-4)
    far = max(diag * 2.0, r_outer * 4.0)
    return cameras, focal, near, far


_FREESPACE_RAYCAST_CHUNK_FACES = 10_000_000


def _chunked_raycast_queries(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    dist_points: np.ndarray | None = None,
    rays: np.ndarray | None = None,
    chunk_faces: int = _FREESPACE_RAYCAST_CHUNK_FACES,
    progress: Progress | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Evaluate exact distance and ray-hit queries by streaming Embree scenes in face chunks."""
    from .mesh_simplification import _trim_free_heap_pages

    min_dists = (
        np.full(len(dist_points), np.inf, dtype=np.float32) if dist_points is not None else None
    )
    min_hits = np.full(len(rays), np.inf, dtype=np.float32) if rays is not None else None
    dist_tensor = (
        o3d.core.Tensor(np.ascontiguousarray(dist_points, dtype=np.float32))
        if dist_points is not None and len(dist_points)
        else None
    )
    ray_tensor = (
        o3d.core.Tensor(np.ascontiguousarray(rays, dtype=np.float32))
        if rays is not None and len(rays)
        else None
    )
    step = max(1, int(chunk_faces))
    n_verts = len(vertices)
    for start in range(0, len(faces), step):
        if progress is not None:
            progress.update(start, len(faces), detail="raycasting camera clearance by face")
        sub_faces = faces[start : start + step]
        used = np.zeros(n_verts, dtype=bool)
        used[sub_faces] = True
        remap = np.cumsum(used, dtype=np.int32)
        remap -= 1
        verts_f32 = np.ascontiguousarray(vertices[used], dtype=np.float32)
        faces_i32 = np.ascontiguousarray(remap[sub_faces], dtype=np.int32)
        del used, remap, sub_faces
        t_mesh = o3d.t.geometry.TriangleMesh()
        t_mesh.vertex.positions = o3d.core.Tensor(verts_f32)
        t_mesh.triangle.indices = o3d.core.Tensor(faces_i32)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(t_mesh)
        del verts_f32, faces_i32, t_mesh
        if min_dists is not None and dist_tensor is not None:
            chunk_dists = scene.compute_distance(dist_tensor).numpy()
            np.minimum(min_dists, chunk_dists, out=min_dists)
            del chunk_dists
        if min_hits is not None and ray_tensor is not None:
            chunk_hits = scene.cast_rays(ray_tensor)["t_hit"].numpy()
            np.minimum(min_hits, chunk_hits, out=min_hits)
            del chunk_hits
        del scene
        _trim_free_heap_pages()
    return min_dists, min_hits


def _indoor_freespace_cameras(
    mesh: trimesh.Trimesh,
    source_origin: np.ndarray,
    context: dict[str, Any],
    count: int,
    resolution: tuple[int, int],
    fov_degrees: float,
    cell_size: float = 1.25,
    min_clearance: float = 0.35,
    min_ray_clearance: float = 0.65,
    n_occupied_cells: int = 1,
    *,
    progress: Progress | None = None,
    device: str | torch.device | None = None,
    raycast_backend: str = "auto",
    memory_budget_bytes: int | None = None,
    chunk_faces: int | None = None,
    log=log_message,
    stats: dict[str, Any] | None = None,
):
    """Place eye-level cameras in mesh-verified free space, preferring finite surface hits."""
    if raycast_backend not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"unsupported semantic raycast_backend: {raycast_backend}")
    if not len(mesh.faces):
        return [], 0.0, 0.0, 0.0
    from .mesh_simplification import _trim_free_heap_pages

    units_per_meter = 1.0 / float(context.get("meters_per_unit", 1.0))
    if n_occupied_cells > 1:
        count = min(96, max(16, 4 * n_occupied_cells))
        cell_size = 2.0
    cell_size_units = cell_size * units_per_meter
    min_clearance_units = min_clearance * units_per_meter
    min_ray_clearance_units = min_ray_clearance * units_per_meter
    origin = np.asarray(source_origin, dtype=np.float64)

    up_idx = 1 if context["up_axis"] == "Y" else 2
    horiz_idx = [i for i in range(3) if i != up_idx]
    up_vec = np.zeros(3, dtype=np.float64)
    up_vec[up_idx] = 1.0

    cell_points: dict[tuple[int, int], list[np.ndarray]] = {}
    for start, _, centroids, normals in _iter_face_geometry(mesh.vertices, mesh.faces):
        if progress is not None:
            progress.update(start, len(mesh.faces), detail="finding indoor camera stations by face")
        upward = normals[:, up_idx] >= 0.7
        if not np.any(upward):
            continue
        up_pts = centroids[upward]
        bins = np.floor((up_pts[:, horiz_idx] + origin[horiz_idx]) / cell_size_units).astype(
            np.int64
        )
        up_pts_f32 = up_pts.astype(np.float32)
        unique_bins, inv = np.unique(bins, axis=0, return_inverse=True)
        inv = inv.ravel()
        for idx, b in enumerate(unique_bins):
            key = (int(b[0]), int(b[1]))
            cell_points.setdefault(key, []).append(up_pts_f32[inv == idx])

    if not cell_points:
        return [], 0.0, 0.0, 0.0

    rep_points = []
    for key in sorted(cell_points):
        chunks = cell_points[key]
        if sum(len(chunk) for chunk in chunks) < 5:
            continue
        c_pts = np.concatenate(chunks, axis=0)
        target_h = float(np.percentile(c_pts[:, up_idx], 20))
        pick = int(np.argmin(np.abs(c_pts[:, up_idx] - target_h)))
        rep_points.append(c_pts[pick].astype(np.float64))
    cell_points.clear()
    if not rep_points:
        return [], 0.0, 0.0, 0.0

    rep_arr = np.asarray(rep_points, dtype=np.float64)
    starts = rep_arr + up_vec * (0.1 * units_per_meter)
    heights = (1.35, 1.85)
    cands_all = np.vstack([rep_arr + up_vec * (h_m * units_per_meter) for h_m in heights])
    rays_all = np.vstack(
        [np.hstack((starts, np.broadcast_to(up_vec, starts.shape))) for _ in heights]
    ).astype(np.float32)

    warp_raycaster = None
    if raycast_backend in {"auto", "cuda"}:
        target_device = torch.device(device) if device is not None else torch.device("cuda:0")
        if target_device.type != "cuda" or not torch.cuda.is_available():
            if raycast_backend == "cuda":
                raise RuntimeError(
                    "semantic.raycast_backend 'cuda' requires an available CUDA device "
                    f"(got {target_device})"
                )
        else:
            from ._semantic_raycast_warp import create_warp_mesh_raycaster

            warp_raycaster = create_warp_mesh_raycaster(
                mesh.vertices,
                mesh.faces,
                device=target_device,
                max_dist_points=len(cands_all),
                max_rays=max(len(rays_all), count * 4),
                memory_budget_bytes=memory_budget_bytes,
                chunk_faces=chunk_faces,
                log=log,
                stats=stats,
            )

    scene = None
    try:
        if warp_raycaster is not None:
            dists_all, hits_all = warp_raycaster.query(
                dist_points=cands_all, rays=rays_all, progress=progress
            )
            assert dists_all is not None and hits_all is not None
        else:
            use_chunked = len(mesh.faces) > _FREESPACE_RAYCAST_CHUNK_FACES
            if not use_chunked:
                verts_f32 = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
                faces_i32 = np.ascontiguousarray(mesh.faces, dtype=np.int32)
                t_mesh = o3d.t.geometry.TriangleMesh()
                t_mesh.vertex.positions = o3d.core.Tensor(verts_f32)
                t_mesh.triangle.indices = o3d.core.Tensor(faces_i32)
                scene = o3d.t.geometry.RaycastingScene()
                scene.add_triangles(t_mesh)
                del verts_f32, faces_i32, t_mesh
                _trim_free_heap_pages()
                dists_all = scene.compute_distance(
                    o3d.core.Tensor(cands_all.astype(np.float32))
                ).numpy()
                hits_all = scene.cast_rays(o3d.core.Tensor(rays_all))["t_hit"].numpy()
            else:
                dists_all, hits_all = _chunked_raycast_queries(
                    mesh.vertices,
                    mesh.faces,
                    dist_points=cands_all,
                    rays=rays_all,
                    progress=progress,
                )
                assert dists_all is not None and hits_all is not None

        n_rep = len(rep_arr)

        def _find_stations(clearance_thresh: float) -> list[np.ndarray]:
            stations_out: list[np.ndarray] = []
            for idx_h, h_m in enumerate(heights):
                h = h_m * units_per_meter
                sl = slice(idx_h * n_rep, (idx_h + 1) * n_rep)
                ok = (dists_all[sl] >= clearance_thresh) & (
                    hits_all[sl] > (h - 0.05 * units_per_meter)
                )
                if np.any(ok):
                    stations_out.extend(cands_all[sl][ok])
            return stations_out

        valid_cands = _find_stations(min_clearance_units)
        if len(valid_cands) < 4:
            valid_cands = _find_stations(0.25 * units_per_meter)
        if not valid_cands:
            return [], 0.0, 0.0, 0.0

        cand_arr = np.asarray(valid_cands, dtype=np.float64)
        max_stations = max(6, count // 3) if n_occupied_cells > 1 else max(6, count // 4)
        selected_idx = [0]
        min_dists = np.linalg.norm(cand_arr - cand_arr[0], axis=1)
        while len(selected_idx) < min(max_stations, len(cand_arr)):
            nxt = int(np.argmax(min_dists))
            if min_dists[nxt] < 0.4 * units_per_meter:
                break
            selected_idx.append(nxt)
            min_dists = np.minimum(min_dists, np.linalg.norm(cand_arr - cand_arr[nxt], axis=1))
        stations = cand_arr[selected_idx]

        pitch = math.radians(-22.0)
        cos_p, sin_p = math.cos(pitch), math.sin(pitch)
        h0, h1 = horiz_idx
        diag_src = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
        max_hit = max(diag_src * 1.5, 4.0 * units_per_meter)

        ray_meta: list[tuple[int, np.ndarray, np.ndarray]] = []
        ray_rows: list[np.ndarray] = []
        for s_idx, pos in enumerate(stations):
            for k in range(4):
                az = math.radians(k * 90.0 + (s_idx % 2) * 45.0)
                direction = np.zeros(3, dtype=np.float64)
                direction[h0] = cos_p * math.cos(az)
                direction[h1] = cos_p * math.sin(az)
                direction[up_idx] = sin_p
                ray_meta.append((s_idx, pos, direction))
                ray_rows.append(np.concatenate((pos, direction)).astype(np.float32))
        station_rays = np.asarray(ray_rows, dtype=np.float32)
        if warp_raycaster is not None:
            _, station_hits = warp_raycaster.query(rays=station_rays, progress=progress)
            assert station_hits is not None
        elif scene is None:
            _, station_hits = _chunked_raycast_queries(
                mesh.vertices, mesh.faces, rays=station_rays, progress=progress
            )
            assert station_hits is not None
        else:
            station_hits = scene.cast_rays(o3d.core.Tensor(station_rays))["t_hit"].numpy()
    finally:
        if warp_raycaster is not None:
            warp_raycaster.close()
        del scene

    def _collect_candidates(clearance_floor: float):
        found = []
        for (s_idx, pos, direction), t_raw in zip(ray_meta, station_hits, strict=True):
            t_hit = float(t_raw)
            # Reject void-facing rays so cameras look at observed geometry.
            if not math.isfinite(t_hit) or t_hit > max_hit:
                continue
            if t_hit >= clearance_floor:
                found.append(
                    (s_idx, t_hit, pos, pos + direction * min(t_hit, 2.0 * units_per_meter))
                )
        return found

    candidates = _collect_candidates(min_ray_clearance_units)
    if len(candidates) < 8:
        candidates = _collect_candidates(0.35 * units_per_meter)
    if not candidates:
        return [], 0.0, 0.0, 0.0

    # Prefer balanced station coverage with moderate finite hit distances.
    # Quantize to 1e-4 m (0.1 mm) so float32 raycast rounding does not flip exact ties.
    candidates.sort(key=lambda x: -round(x[1] / units_per_meter, 4))
    chosen = []
    chosen_ids: set[int] = set()
    per_station: dict[int, int] = {}
    for pass_limit in (2, 3, 4):
        for idx, item in enumerate(candidates):
            if len(chosen) >= count:
                break
            if idx in chosen_ids:
                continue
            if per_station.get(item[0], 0) < pass_limit:
                chosen.append(item)
                chosen_ids.add(idx)
                per_station[item[0]] = per_station.get(item[0], 0) + 1
        if len(chosen) >= count:
            break

    cameras = []
    for _, _, pos_centered, tgt_centered in chosen:
        pos_src = pos_centered + origin
        tgt_src = tgt_centered + origin
        pos_norm = _source_to_normalized(pos_src[None, :], context)[0]
        tgt_norm = _source_to_normalized(tgt_src[None, :], context)[0]
        cameras.append(_camera_matrices(pos_norm, tgt_norm))

    scale = float(context["normalization_scale"])
    meter_scale = scale * units_per_meter
    near = max(0.08 * meter_scale, 1e-4)
    far = max(diag_src * 1.5 * scale, near * 20.0)
    height = int(resolution[1])
    focal = height / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))
    return cameras, focal, near, far


class _VoxelFieldAccumulator:
    """Incrementally aggregate per-view semantic predictions into a sparse voxel grid."""

    def __init__(
        self,
        context: dict[str, Any],
        *,
        pixel_offset: float = 0.5,
        stride: int = 1,
        voxel_multiplier: float = 2.0,
        compact_threshold: int = 2_000_000,
    ) -> None:
        self.context = context
        self.voxel_size = float(context["voxel_size"]) * voxel_multiplier
        self.pixel_offset = float(pixel_offset)
        self.stride = int(stride)
        self.compact_threshold = max(1, int(compact_threshold))
        self.num_coarse = len(CLASS_NAMES)
        self._keys: np.ndarray | None = None
        self._scores: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._normals: np.ndarray | None = None
        self._counts: np.ndarray | None = None
        self._pending_keys: list[np.ndarray] = []
        self._pending_scores: list[np.ndarray] = []
        self._pending_weights: list[np.ndarray] = []
        self._pending_normals: list[np.ndarray] = []
        self._pending_counts: list[np.ndarray] = []
        self._pending_voxel_count = 0

    def add_view(
        self,
        *,
        intrinsic: np.ndarray,
        w2c: np.ndarray,
        depth: np.ndarray,
        alpha: np.ndarray,
        valid: np.ndarray,
        edge_ok: np.ndarray,
        cam_normals: np.ndarray,
        coarse_probs: np.ndarray,
        conf: np.ndarray,
    ) -> None:
        mask = valid & edge_ok
        if self.stride > 1:
            sub = np.zeros_like(mask, dtype=bool)
            sub[:: self.stride, :: self.stride] = True
            ys, xs = np.nonzero(mask & sub)
        else:
            ys, xs = np.nonzero(mask)
        if not len(ys):
            return

        c2w = np.linalg.inv(w2c)
        ds = depth[ys, xs]
        cam_pts = np.column_stack(
            (
                (xs + self.pixel_offset - intrinsic[0, 2]) * ds / intrinsic[0, 0],
                (ys + self.pixel_offset - intrinsic[1, 2]) * ds / intrinsic[1, 1],
                ds,
                np.ones(len(ds)),
            )
        )
        pts_norm = (cam_pts @ c2w.T)[:, :3]
        pts_src = _normalized_to_source(pts_norm, self.context)

        ray = cam_pts[:, :3]
        ray_norm = np.linalg.norm(ray, axis=1, keepdims=True)
        ray_dir = -ray / np.maximum(ray_norm, 1e-8)
        cn = cam_normals[ys, xs]
        cos_angle = np.clip(np.sum(cn * ray_dir, axis=1), 0.05, 1.0)
        n_norm = cn @ c2w[:3, :3].T
        n_src = n_norm @ self.context["coordinate_transform"]

        w = (alpha[ys, xs] * conf[ys, xs] * cos_angle).astype(np.float32)
        p = coarse_probs[:, ys, xs].T.astype(np.float32)
        keep = w > 1e-4
        if not np.any(keep):
            return

        ijk = np.floor(pts_src[keep] / self.voxel_size).astype(np.int32)
        sc = p[keep] * w[keep, None]
        wt = w[keep]
        nr = n_src[keep].astype(np.float32) * w[keep, None]

        # Deduplicate voxels within each view to bound CPU RAM and count unique views directly.
        order_v = (
            np.ascontiguousarray(ijk, dtype=np.int32)
            .view([("i", np.int32), ("j", np.int32), ("k", np.int32)])
            .ravel()
        )
        perm_v = np.argsort(order_v, kind="mergesort")
        ijk_s = ijk[perm_v]
        new_v = (
            np.r_[True, np.any(ijk_s[1:] != ijk_s[:-1], axis=1)]
            if len(ijk_s) > 1
            else np.asarray([True])
        )
        vid = np.cumsum(new_v) - 1
        nv = int(vid[-1]) + 1
        v_scores = np.zeros((nv, self.num_coarse), dtype=np.float32)
        np.add.at(v_scores, vid, sc[perm_v])
        v_weights = np.bincount(vid, weights=wt[perm_v], minlength=nv).astype(np.float32)
        v_normals = np.zeros((nv, 3), dtype=np.float32)
        np.add.at(v_normals, vid, nr[perm_v])

        self._pending_keys.append(ijk_s[new_v])
        self._pending_scores.append(v_scores)
        self._pending_weights.append(v_weights)
        self._pending_normals.append(v_normals)
        self._pending_counts.append(np.ones(nv, dtype=np.int32))
        self._pending_voxel_count += nv
        if self._pending_voxel_count >= self.compact_threshold:
            self._compact()

    def _compact(self) -> None:
        if not self._pending_keys:
            return
        keys_parts = self._pending_keys if self._keys is None else [self._keys, *self._pending_keys]
        scores_parts = (
            self._pending_scores if self._scores is None else [self._scores, *self._pending_scores]
        )
        weights_parts = (
            self._pending_weights
            if self._weights is None
            else [self._weights, *self._pending_weights]
        )
        normals_parts = (
            self._pending_normals
            if self._normals is None
            else [self._normals, *self._pending_normals]
        )
        counts_parts = (
            self._pending_counts if self._counts is None else [self._counts, *self._pending_counts]
        )
        keys_arr = np.concatenate(keys_parts, axis=0)
        scores_arr = np.concatenate(scores_parts, axis=0)
        weights_arr = np.concatenate(weights_parts, axis=0)
        normals_arr = np.concatenate(normals_parts, axis=0)
        counts_arr = np.concatenate(counts_parts, axis=0)
        self._pending_keys.clear()
        self._pending_scores.clear()
        self._pending_weights.clear()
        self._pending_normals.clear()
        self._pending_counts.clear()
        self._pending_voxel_count = 0
        del keys_parts, scores_parts, weights_parts, normals_parts, counts_parts

        order_all = (
            np.ascontiguousarray(keys_arr, dtype=np.int32)
            .view([("i", np.int32), ("j", np.int32), ("k", np.int32)])
            .ravel()
        )
        perm = np.argsort(order_all, kind="mergesort")
        keys_s = keys_arr[perm]
        new_voxel = (
            np.r_[True, np.any(keys_s[1:] != keys_s[:-1], axis=1)]
            if len(keys_s) > 1
            else np.asarray([True])
        )
        vox_id = np.cumsum(new_voxel) - 1
        num_vox = int(vox_id[-1]) + 1

        self._keys = np.ascontiguousarray(keys_s[new_voxel])
        agg_scores = np.zeros((num_vox, self.num_coarse), dtype=np.float32)
        np.add.at(agg_scores, vox_id, scores_arr[perm])
        self._scores = agg_scores
        self._weights = np.bincount(vox_id, weights=weights_arr[perm], minlength=num_vox).astype(
            np.float32
        )
        agg_normals = np.zeros((num_vox, 3), dtype=np.float32)
        np.add.at(agg_normals, vox_id, normals_arr[perm])
        self._normals = agg_normals
        agg_counts = np.zeros(num_vox, dtype=np.int32)
        np.add.at(agg_counts, vox_id, counts_arr[perm])
        self._counts = agg_counts

    def finalize(self, *, source_origin: np.ndarray | None = None) -> dict[str, np.ndarray]:
        self._compact()
        if self._keys is None or not len(self._keys):
            return {
                "centers": np.empty((0, 3), dtype=np.float32),
                "scores": np.empty((0, self.num_coarse), dtype=np.float32),
                "weights": np.empty(0, dtype=np.float32),
                "normals": np.empty((0, 3), dtype=np.float32),
                "view_counts": np.empty(0, dtype=np.int32),
            }
        assert self._scores is not None
        assert self._weights is not None
        assert self._normals is not None
        assert self._counts is not None
        nlen = np.linalg.norm(self._normals, axis=1, keepdims=True)
        agg_normals = np.where(nlen > 1e-6, self._normals / np.maximum(nlen, 1e-6), 0.0).astype(
            np.float32
        )
        centers_f64 = (self._keys.astype(np.float64) + 0.5) * self.voxel_size
        if source_origin is not None:
            centers_f64 -= np.asarray(source_origin, dtype=np.float64)
        return {
            "centers": centers_f64.astype(np.float32),
            "scores": self._scores,
            "weights": self._weights,
            "normals": agg_normals,
            "view_counts": self._counts,
        }


def _aggregate_multiview_voxel_field(
    view_records: list[dict[str, Any]],
    context: dict[str, Any],
    pixel_offset: float = 0.5,
    stride: int = 1,
    voxel_multiplier: float = 2.0,
) -> dict[str, np.ndarray]:
    """Aggregate valid per-pixel coarse probabilities into a sparse source-frame voxel grid."""
    accumulator = _VoxelFieldAccumulator(
        context,
        pixel_offset=pixel_offset,
        stride=stride,
        voxel_multiplier=voxel_multiplier,
    )
    for rec in view_records:
        accumulator.add_view(
            intrinsic=rec["intrinsic"],
            w2c=rec["w2c"],
            depth=rec["depth"],
            alpha=rec["alpha"],
            valid=rec["valid"],
            edge_ok=rec["edge_ok"],
            cam_normals=rec["cam_normals"],
            coarse_probs=rec["coarse_probs"],
            conf=rec["conf"],
        )
    return accumulator.finalize(source_origin=None)


def _transfer_multiview(
    mesh: trimesh.Trimesh,
    field: dict[str, np.ndarray],
    voxel_size: float,
    *,
    source_origin: np.ndarray | None = None,
    radius_voxels: float = 1.5,
    normal_dot_min: float = 0.3,
    normal_weight_power: float = 0.0,
    batch_size: int = _FACE_BATCH_SIZE,
    include_probs: bool = False,
    progress: Progress | None = None,
    device: str | torch.device | None = None,
    transfer_backend: str = "auto",
    memory_budget_bytes: int | None = None,
    log=log_message,
    stats: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Transfer sparse voxel semantic field to mesh faces in bounded-memory batches."""
    if transfer_backend not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"unsupported semantic transfer_backend: {transfer_backend}")
    n_faces = len(mesh.faces)
    num_coarse = len(CLASS_NAMES)
    labels = np.zeros(n_faces, dtype=np.int32)
    confs = np.zeros(n_faces, dtype=np.float32)
    views = np.zeros(n_faces, dtype=np.int32)
    probs = np.zeros((n_faces, num_coarse), dtype=np.float32) if include_probs else None
    centroids_out = np.zeros((n_faces, 3), dtype=np.float32) if include_probs else None

    if not len(field["centers"]) or not n_faces:
        result: dict[str, np.ndarray] = {
            "labels": labels,
            "confidences": confs,
            "views": views,
        }
        if include_probs:
            assert probs is not None and centroids_out is not None
            if source_origin is not None and n_faces:
                origin = np.asarray(source_origin, dtype=np.float64)
                for start, end, c_batch, _ in _iter_face_geometry(
                    mesh.vertices, mesh.faces, batch_size=batch_size
                ):
                    centroids_out[start:end] = (c_batch + origin).astype(np.float32)
            elif n_faces:
                for start, end, c_batch, _ in _iter_face_geometry(
                    mesh.vertices, mesh.faces, batch_size=batch_size
                ):
                    centroids_out[start:end] = c_batch.astype(np.float32)
            result["probs"] = probs
            result["face_centroids"] = centroids_out
        return result

    if transfer_backend in {"auto", "cuda"}:
        target_device = torch.device(device) if device is not None else torch.device("cuda:0")
        if target_device.type != "cuda" or not torch.cuda.is_available():
            if transfer_backend == "cuda":
                raise RuntimeError(
                    "semantic.transfer_backend 'cuda' requires an available CUDA device "
                    f"(got {target_device})"
                )
        else:
            from ._semantic_transfer_warp import transfer_multiview_warp

            warp_result = transfer_multiview_warp(
                mesh.vertices,
                mesh.faces,
                field,
                voxel_size,
                source_origin=source_origin,
                radius_voxels=radius_voxels,
                normal_dot_min=normal_dot_min,
                normal_weight_power=normal_weight_power,
                batch_size=batch_size,
                include_probs=include_probs,
                device=target_device,
                memory_budget_bytes=memory_budget_bytes,
                progress=progress,
                log=log,
                stats=stats,
            )
            if warp_result is not None:
                return warp_result

    tree = cKDTree(field["centers"])
    radius = radius_voxels * voxel_size
    n_vox = len(field["centers"])
    origin = np.asarray(source_origin, dtype=np.float64) if source_origin is not None else None
    f_normals_field = field["normals"]
    f_scores = field["scores"]
    f_view_counts = field["view_counts"]
    inv_voxel = 1.0 / max(voxel_size, 1e-6)

    for start, end, c_batch, n_batch in _iter_face_geometry(
        mesh.vertices, mesh.faces, batch_size=batch_size
    ):
        if progress is not None:
            progress.update(start, n_faces, detail="transferring labels by face")
        if origin is not None:
            c_batch = c_batch + origin
        c_f32 = c_batch.astype(np.float32, copy=False)
        n_f32 = n_batch.astype(np.float32, copy=False)
        if centroids_out is not None:
            centroids_out[start:end] = c_f32

        dists, idxs = tree.query(c_f32, k=8, distance_upper_bound=radius)
        valid_hit = idxs < n_vox
        safe_idx = np.where(valid_hit, idxs, 0)
        v_normals = f_normals_field[safe_idx]
        dot = np.abs(np.sum(v_normals * n_f32[:, None, :], axis=-1))
        n_len = np.linalg.norm(v_normals, axis=-1)
        normal_ok = (n_len < 0.2) | (dot >= normal_dot_min)
        use = valid_hit & normal_ok
        dist_w = np.exp(-0.5 * (np.where(use, dists, 0.0) * inv_voxel) ** 2).astype(np.float32)
        if normal_weight_power > 0.0:
            ang_w = np.where(
                n_len < 0.2, 1.0, np.power(np.clip(dot, 0.0, 1.0), normal_weight_power)
            )
            dist_w *= ang_w.astype(np.float32)
        dist_w *= use.astype(np.float32)

        face_scores = np.einsum("fk,fkc->fc", dist_w, f_scores[safe_idx])
        views[start:end] = np.max(np.where(use, f_view_counts[safe_idx], 0), axis=1).astype(
            np.int32
        )

        total = face_scores.sum(axis=1)
        has_score = total > 1e-6
        batch_probs = np.zeros_like(face_scores)
        batch_probs[has_score] = face_scores[has_score] / total[has_score, None]
        if probs is not None:
            probs[start:end] = batch_probs
        valid_probs = batch_probs[:, 1:]
        valid_sum = valid_probs.sum(axis=1)
        best_cls = np.argmax(valid_probs, axis=1) + 1
        best_conf = np.where(
            valid_sum > 1e-6, valid_probs.max(axis=1) / np.maximum(valid_sum, 1e-6), 0.0
        )
        confs[start:end] = (best_conf * valid_sum).astype(np.float32)
        labels[start:end] = np.where(has_score & (valid_sum > 1e-6), best_cls, UNKNOWN_ID).astype(
            np.int32
        )

    result = {
        "labels": labels,
        "confidences": confs,
        "views": views,
    }
    if include_probs:
        assert probs is not None and centroids_out is not None
        result["probs"] = probs
        result["face_centroids"] = centroids_out
    return result


def _sidecar_cache_key(
    context: dict[str, Any],
    semantic_settings: dict[str, Any],
    mesh: trimesh.Trimesh,
) -> str:
    bounds = (
        np.round(np.asarray(mesh.bounds, dtype=np.float64), 6).tolist() if len(mesh.faces) else []
    )
    payload = {
        "schema_version": 4,
        "source_sha256": context["source_sha256"],
        "model": semantic_settings["model"],
        "camera_mode": semantic_settings["camera_mode"],
        "up_axis": context["up_axis"],
        "voxel_size": float(context["voxel_size"]),
        "semantic_resolution": [512, 512],
        "semantic_voxel_multiplier": 2.0,
        "pixel_stride": 1,
        "vertical_fov_degrees": float(context.get("vertical_fov_degrees", 60.0)),
        "min_alpha": float(context.get("min_alpha", 0.5)),
        "mesh_vertices": int(len(mesh.vertices)),
        "mesh_faces": int(len(mesh.faces)),
        "mesh_bounds": bounds,
    }
    meters_per_unit = float(context.get("meters_per_unit", 1.0))
    if meters_per_unit != 1.0:
        payload["meters_per_unit"] = meters_per_unit
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _save_sidecar(path: Path, key: str, sidecar: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    metadata = {
        "model": sidecar.get("model"),
        "commit": sidecar.get("commit"),
        "camera_count": int(sidecar.get("camera_count", 0)),
        "inference_seconds": float(sidecar.get("inference_seconds", 0.0)),
    }
    voxel_field = sidecar.get("voxel_field")
    try:
        with temporary.open("wb") as stream:
            if voxel_field is not None:
                np.savez(
                    stream,
                    cache_key=np.asarray(key),
                    labels=np.asarray(sidecar["labels"], dtype=np.int32),
                    confidences=np.asarray(sidecar["confidences"], dtype=np.float32),
                    views=np.asarray(sidecar["views"], dtype=np.int32),
                    voxel_centers=np.asarray(voxel_field["centers"], dtype=np.float32),
                    voxel_scores=np.asarray(voxel_field["scores"], dtype=np.float32),
                    voxel_normals=np.asarray(voxel_field["normals"], dtype=np.float32),
                    voxel_view_counts=np.asarray(voxel_field["view_counts"], dtype=np.int32),
                    voxel_size=np.asarray(float(voxel_field["voxel_size"]), dtype=np.float64),
                    metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
                )
            elif "probs" in sidecar and "face_centroids" in sidecar:
                np.savez(
                    stream,
                    cache_key=np.asarray(key),
                    labels=np.asarray(sidecar["labels"], dtype=np.int32),
                    confidences=np.asarray(sidecar["confidences"], dtype=np.float32),
                    views=np.asarray(sidecar["views"], dtype=np.int32),
                    probs=np.asarray(sidecar["probs"], dtype=np.float32),
                    face_centroids=np.asarray(sidecar["face_centroids"], dtype=np.float32),
                    metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
                )
            else:
                np.savez(
                    stream,
                    cache_key=np.asarray(key),
                    labels=np.asarray(sidecar["labels"], dtype=np.int32),
                    confidences=np.asarray(sidecar["confidences"], dtype=np.float32),
                    views=np.asarray(sidecar["views"], dtype=np.int32),
                    metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
                )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_sidecar(path: Path, key: str, *, voxel_field_only: bool = False) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["cache_key"].item()) != key:
                return None
            metadata = json.loads(str(archive["metadata"].item()))
            has_voxel = "voxel_centers" in archive.files
            result: dict[str, Any] = {
                "model": metadata.get("model"),
                "commit": metadata.get("commit"),
                "camera_count": int(metadata.get("camera_count", 0)),
                "inference_seconds": float(metadata.get("inference_seconds", 0.0)),
                "cache_reused": True,
            }
            if not (voxel_field_only and has_voxel):
                result["labels"] = np.asarray(archive["labels"], dtype=np.int32)
                result["confidences"] = np.asarray(archive["confidences"], dtype=np.float32)
                result["views"] = np.asarray(archive["views"], dtype=np.int32)
            if has_voxel:
                result["voxel_field"] = {
                    "centers": np.asarray(archive["voxel_centers"], dtype=np.float32),
                    "scores": np.asarray(archive["voxel_scores"], dtype=np.float32),
                    "normals": np.asarray(archive["voxel_normals"], dtype=np.float32),
                    "view_counts": np.asarray(archive["voxel_view_counts"], dtype=np.int32),
                    "voxel_size": float(archive["voxel_size"].item()),
                }
            elif "probs" in archive.files and "face_centroids" in archive.files:
                result["probs"] = np.asarray(archive["probs"], dtype=np.float32)
                result["face_centroids"] = np.asarray(archive["face_centroids"], dtype=np.float32)
            return result
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _load_eomt(model_id: str, device: torch.device):
    from huggingface_hub import utils as hub_utils
    from transformers.utils import logging as transformers_logging

    auto_processor_cls, model_cls, image_cls = _import_semantic_dependencies()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    transformers_progress = transformers_logging.is_progress_bar_enabled()
    hub_progress = not hub_utils.are_progress_bars_disabled()
    transformers_logging.disable_progress_bar()
    try:
        processor = auto_processor_cls.from_pretrained(model_id)
        model = model_cls.from_pretrained(model_id, dtype=dtype).to(device)
    finally:
        if transformers_progress:
            transformers_logging.enable_progress_bar()
        if hub_progress and hub_utils.are_progress_bars_disabled():
            hub_utils.enable_progress_bars()
        elif not hub_progress and not hub_utils.are_progress_bars_disabled():
            hub_utils.disable_progress_bars()
    model.eval()
    commit = getattr(model.config, "_commit_hash", None)
    if commit is None:
        try:
            from huggingface_hub import model_info

            commit = model_info(model_id).sha
        except Exception:
            commit = None
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    return processor, model, image_cls, dtype, commit, id2label


@torch.inference_mode()
def _infer_view(
    processor,
    model,
    image_cls,
    dtype,
    device: torch.device,
    rgb_u8: np.ndarray,
    coarse_lut: np.ndarray,
    bg_mask: np.ndarray | None,
):
    img_arr = rgb_u8.copy()
    if bg_mask is not None:
        img_arr[bg_mask] = 128
    image = image_cls.fromarray(img_arr)
    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
    extra = {k: v for k, v in inputs.items() if k != "pixel_values"}
    t0 = time.perf_counter()
    outputs = model(pixel_values=pixel_values, **extra)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    h, w, _ = rgb_u8.shape
    post = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[(h, w)], return_segmentation_scores=True
    )[0]
    scores = post.segmentation_scores.float()
    coarse_scores = torch.zeros((len(CLASS_NAMES), h, w), dtype=torch.float32, device=scores.device)
    lut_t = torch.as_tensor(coarse_lut, dtype=torch.long, device=scores.device)
    num_c = min(scores.shape[0], lut_t.shape[0])
    coarse_scores.index_add_(0, lut_t[:num_c], scores[:num_c])
    total = coarse_scores.sum(dim=0, keepdim=True)
    coarse_probs = coarse_scores / torch.clamp(total, min=1e-6)
    valid_probs = coarse_probs[1:]
    conf, _ = valid_probs.max(dim=0)
    return coarse_probs.cpu().numpy(), conf.cpu().numpy(), elapsed


def run_semantic_inference(
    mesh: trimesh.Trimesh,
    semantic_settings: dict[str, Any],
    context: dict[str, Any],
    *,
    log=log_message,
) -> dict[str, Any]:
    """Run opt-in post-TSDF semantic segmentation and return a face-aligned sidecar."""
    if "precomputed_sidecar" in context and context["precomputed_sidecar"] is not None:
        return context["precomputed_sidecar"]

    # Check optional dependencies before heavy loading/rendering on cache miss.
    source_origin = np.asarray(context.get("source_origin", np.zeros(3)), dtype=np.float64)
    work_dir = context.get("work_dir")
    cache_key = _sidecar_cache_key(context, semantic_settings, mesh)
    cache_path = (
        Path(work_dir) / f"semantic_sidecar_{cache_key[:12]}.npz" if work_dir is not None else None
    )
    if cache_path is not None:
        cached = _load_sidecar(cache_path, cache_key)
        if cached is not None and len(cached["labels"]) == len(mesh.faces):
            log(f"[semantic] reused sidecar cache ({len(cached['labels']):,} faces)")
            return cached

    _import_semantic_dependencies()
    from gsplat import rasterization

    device = context.get("device")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    model_id = semantic_settings["model"]
    camera_mode = semantic_settings["camera_mode"]
    width, height = 512, 512
    fov_degrees = float(context.get("vertical_fov_degrees", 60.0))
    alpha_threshold = float(context.get("min_alpha", 0.5))
    voxel_size = float(context["voxel_size"])
    norm_voxel = voxel_size * float(context["normalization_scale"])

    # Compute mesh-based regions and indoor freespace cameras before loading PLY/EoMT
    # so the Embree BVH is released prior to Gaussian and model allocations.
    log(f"[semantic] planning cameras mode={camera_mode} faces={len(mesh.faces):,}")
    camera_progress = Progress("[semantic]", emit=log)
    occupied_cells = _occupied_surface_cells(mesh, source_origin, context, progress=camera_progress)
    n_cells = max(1, len(occupied_cells))
    cameras_groups: list[tuple[list[tuple[np.ndarray, np.ndarray]], float, float, float]] = []
    if camera_mode in ("indoor_freespace", "combined"):
        cams_f, focal_f, near_f, far_f = _indoor_freespace_cameras(
            mesh,
            source_origin,
            context,
            16,
            (width, height),
            fov_degrees,
            n_occupied_cells=n_cells,
            progress=camera_progress,
            device=device,
            raycast_backend=str(semantic_settings.get("raycast_backend", "auto")),
            memory_budget_bytes=context.get("semantic_raycast_memory_budget_bytes"),
            log=log,
        )
        if cams_f:
            cameras_groups.append((cams_f, focal_f, near_f, far_f))
        from .mesh_simplification import _trim_free_heap_pages

        _trim_free_heap_pages()

    log(f"[semantic] loading model={model_id} on {device} (first use may download model files)")
    with Progress("[semantic]", emit=log).waiting("loading model files"):
        processor, model, image_cls, dtype, commit, id2label = _load_eomt(model_id, device)
    coarse_lut, _ = build_coarse_mapping(id2label)

    log("[semantic] loading source Gaussians for color rendering")
    data = read_gaussian_ply(context["ply_path"])
    missing_dc = [f"f_dc_{c}" for c in range(3) if f"f_dc_{c}" not in data.columns]
    if missing_dc:
        raise ValueError(
            f"Semantic postprocessing requires Gaussian SH color properties "
            f"({', '.join(missing_dc)}) in the input PLY"
        )
    active = context.get("active_indices")
    indices = np.arange(data.count, dtype=np.int64) if active is None else np.asarray(active)
    src_pts = data.positions_at(indices).astype(np.float64, copy=False)
    pts_norm = _source_to_normalized(src_pts, context).astype(np.float32)
    scales_log = np.column_stack(
        [data.columns[f"scale_{axis}"][indices] for axis in range(3)]
    ).astype(np.float64)
    scales = (np.exp(scales_log) * float(context["normalization_scale"])).astype(np.float32)
    quats = _transformed_quaternions(data, indices, context["up_axis"])
    opacity = _activated_opacity(data.columns, indices).astype(np.float32)
    sh_dc = np.column_stack([data.columns[f"f_dc_{c}"][indices] for c in range(3)]).astype(
        np.float32
    )[:, None, :]

    means_gpu = torch.as_tensor(pts_norm, device=device)
    quats_gpu = torch.as_tensor(quats, device=device)
    scales_gpu = torch.as_tensor(scales, device=device)
    opacities_gpu = torch.as_tensor(opacity, device=device)
    colors_gpu = torch.as_tensor(sh_dc, device=device)

    core_lower = pts_norm.min(axis=0)
    core_upper = pts_norm.max(axis=0)
    del data, indices, src_pts, scales_log, scales, quats, opacity, sh_dc

    if camera_mode in ("auto_surface", "combined"):
        cams_a, focal_a, near_a, far_a = _auto_surface_cameras(
            pts_norm,
            core_lower,
            core_upper,
            context,
            16,
            (width, height),
            fov_degrees,
            occupied_cells=occupied_cells,
        )
        if cams_a:
            cameras_groups.insert(0, (cams_a, focal_a, near_a, far_a))
    if not cameras_groups:
        cams_a, focal_a, near_a, far_a = _auto_surface_cameras(
            pts_norm, core_lower, core_upper, context, 16, (width, height), fov_degrees
        )
        cameras_groups.append((cams_a, focal_a, near_a, far_a))
    del pts_norm

    accumulator = _VoxelFieldAccumulator(context, pixel_offset=0.5, stride=1, voxel_multiplier=2.0)
    infer_seconds = 0.0
    total_cams = sum(len(group[0]) for group in cameras_groups)
    log(
        f"[semantic] rendering and inferring {total_cams} views "
        f"(regions={n_cells}, resolution={width}x{height})"
    )
    view_progress = Progress("[semantic]", emit=log)
    rendered_views = 0

    for cameras, focal, near, far in cameras_groups:
        intrinsic_matrix = np.asarray(
            ((focal, 0.0, width / 2.0), (0.0, focal, height / 2.0), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        intrinsics_gpu = torch.as_tensor(
            intrinsic_matrix, dtype=torch.float32, device=device
        ).unsqueeze(0)

        for _, w2c in cameras:
            camera_tensor = torch.as_tensor(w2c, dtype=torch.float32, device=device).unsqueeze(0)
            with _gsplat_first_use(device, log), torch.inference_mode():
                rendered, alpha, _ = rasterization(
                    means=means_gpu,
                    quats=quats_gpu,
                    scales=scales_gpu,
                    opacities=opacities_gpu,
                    colors=colors_gpu,
                    viewmats=camera_tensor,
                    Ks=intrinsics_gpu,
                    width=width,
                    height=height,
                    near_plane=near,
                    far_plane=far,
                    sh_degree=0,
                    render_mode="RGB+ED",
                    packed=True,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            rgb_f = rendered[0, ..., :3].clamp(0.0, 1.0)
            depth_t = rendered[0, ..., 3]
            alpha_t = alpha[0, ..., 0]
            valid_t = _valid_depth(depth_t, alpha_t, near, far, alpha_threshold)
            rgb_u8 = (rgb_f.cpu().numpy() * 255.0).round().astype(np.uint8)
            depth_np = torch.where(valid_t, depth_t, 0.0).cpu().numpy().astype(np.float32)
            alpha_np = alpha_t.cpu().numpy().astype(np.float32)
            valid_np = valid_t.cpu().numpy()
            edge_ok = _depth_edge_weight(depth_np, valid_np, norm_voxel, 0.03, 2.0) > 0.5
            cam_normals = _estimate_camera_normals(depth_np, intrinsic_matrix, valid_np)

            coarse_probs, conf, dt_inf = _infer_view(
                processor,
                model,
                image_cls,
                dtype,
                device,
                rgb_u8,
                coarse_lut,
                alpha_np < alpha_threshold,
            )
            infer_seconds += dt_inf
            accumulator.add_view(
                intrinsic=intrinsic_matrix,
                w2c=w2c,
                depth=depth_np,
                alpha=alpha_np,
                valid=valid_np,
                edge_ok=edge_ok,
                cam_normals=cam_normals,
                coarse_probs=coarse_probs,
                conf=conf,
            )
            rendered_views += 1
            view_progress.update(rendered_views, total_cams, detail="views inferred")

    del means_gpu, quats_gpu, scales_gpu, opacities_gpu, colors_gpu, model, processor
    if device.type == "cuda":
        torch.cuda.empty_cache()

    log(f"[semantic] transferring labels to {len(mesh.faces):,} mesh faces")
    transfer_progress = Progress("[semantic]", emit=log)
    semantic_voxel_size = voxel_size * 2.0
    field = accumulator.finalize(source_origin=source_origin)
    del accumulator
    gc.collect()
    from .mesh_simplification import _trim_free_heap_pages

    _trim_free_heap_pages()
    transferred = _transfer_multiview(
        mesh,
        field,
        semantic_voxel_size,
        radius_voxels=1.5,
        normal_dot_min=0.3,
        normal_weight_power=0.0,
        progress=transfer_progress,
        device=device,
        transfer_backend=str(semantic_settings.get("transfer_backend", "auto")),
        memory_budget_bytes=context.get("semantic_transfer_memory_budget_bytes"),
        log=log,
    )
    voxel_field = {
        "centers": field["centers"],
        "scores": field["scores"],
        "normals": field["normals"],
        "view_counts": field["view_counts"],
        "voxel_size": semantic_voxel_size,
    }
    del field
    sidecar: dict[str, Any] = {
        **transferred,
        "voxel_field": voxel_field,
        "model": model_id,
        "commit": commit,
        "camera_count": total_cams,
        "inference_seconds": infer_seconds,
        "cache_reused": False,
    }
    if cache_path is not None:
        _save_sidecar(cache_path, cache_key, sidecar)
    log(
        f"[semantic] completed views={total_cams} inference_seconds={infer_seconds:.2f} "
        f"voxels={len(voxel_field['centers']):,} "
        f"labeled_faces={int(np.count_nonzero(sidecar['labels'] > UNKNOWN_ID)):,}/{len(mesh.faces):,}"
    )
    return sidecar


def reproject_semantic_labels(
    sidecar: dict[str, Any],
    target_mesh: trimesh.Trimesh,
    voxel_size: float,
    *,
    batch_size: int = _FACE_BATCH_SIZE,
    device: str | torch.device | None = None,
    transfer_backend: str = "auto",
    memory_budget_bytes: int | None = None,
    log=log_message,
) -> dict[str, Any]:
    """Reproject semantic predictions onto a modified target mesh in bounded-memory batches."""
    voxel_field = sidecar.get("voxel_field")
    if voxel_field is not None:
        return _transfer_multiview(
            target_mesh,
            voxel_field,
            float(voxel_field.get("voxel_size", voxel_size * 2.0)),
            radius_voxels=1.5,
            normal_dot_min=0.3,
            normal_weight_power=0.0,
            batch_size=batch_size,
            device=device,
            transfer_backend=transfer_backend,
            memory_budget_bytes=memory_budget_bytes,
            log=log,
        )

    src_centroids = np.asarray(sidecar["face_centroids"], dtype=np.float32)
    src_probs = np.asarray(sidecar["probs"], dtype=np.float32)
    src_views = np.asarray(sidecar["views"], dtype=np.int32)
    n_dst = len(target_mesh.faces)
    labels = np.zeros(n_dst, dtype=np.int32)
    confs = np.zeros(n_dst, dtype=np.float32)
    views = np.zeros(n_dst, dtype=np.int32)
    if not len(src_centroids) or not n_dst:
        return {
            "labels": labels,
            "confidences": confs,
            "views": views,
        }

    tree = cKDTree(src_centroids)
    radius = 3.0 * voxel_size
    n_src = len(src_centroids)
    inv_voxel = 1.0 / max(voxel_size, 1e-6)
    for start, end, c_batch, _ in _iter_face_geometry(
        target_mesh.vertices, target_mesh.faces, batch_size=batch_size
    ):
        dists, idxs = tree.query(
            c_batch.astype(np.float32, copy=False), k=16, distance_upper_bound=radius
        )
        hit = idxs < n_src
        safe_idx = np.where(hit, idxs, 0)
        w = np.exp(-0.5 * (np.where(hit, dists, 0.0) * inv_voxel) ** 2).astype(np.float32)
        w *= hit.astype(np.float32)
        dst_probs = np.einsum("fk,fkc->fc", w, src_probs[safe_idx])
        w_sum = dst_probs.sum(axis=1)
        valid_dst = w_sum > 1e-6
        norm_probs = np.zeros_like(dst_probs)
        norm_probs[valid_dst] = dst_probs[valid_dst] / w_sum[valid_dst, None]
        valid_cls = norm_probs[:, 1:]
        v_sum = valid_cls.sum(axis=1)
        best_cls = np.argmax(valid_cls, axis=1) + 1
        confs[start:end] = np.where(v_sum > 1e-6, valid_cls.max(axis=1), 0.0).astype(np.float32)
        views[start:end] = np.max(np.where(hit, src_views[safe_idx], 0), axis=1).astype(np.int32)
        labels[start:end] = np.where(valid_dst & (v_sum > 1e-6), best_cls, UNKNOWN_ID).astype(
            np.int32
        )
    return {
        "labels": labels,
        "confidences": confs,
        "views": views,
    }


def semantic_breakdown(
    mask: np.ndarray,
    areas: np.ndarray,
    labels: np.ndarray,
    confidences: np.ndarray,
    views: np.ndarray,
    min_conf: float,
    min_views: int,
    *,
    veto_stairs: bool = False,
) -> dict[str, Any]:
    """Compute trusted semantic area fractions over a boolean face mask."""
    m_areas = areas[mask]
    total = float(m_areas.sum())
    if total <= 0:
        return {
            "total_area": 0.0,
            "known_area": 0.0,
            "known_frac": 0.0,
            "non_floor_frac_of_known": 0.0,
            "floor_frac_of_known": 0.0,
        }
    trusted = (
        (labels[mask] != UNKNOWN_ID) & (confidences[mask] >= min_conf) & (views[mask] >= min_views)
    )
    eff_labels = np.where(trusted, labels[mask], UNKNOWN_ID)
    class_areas = {
        name: float(m_areas[eff_labels == cid].sum()) for cid, name in enumerate(CLASS_NAMES)
    }
    known_area = total - class_areas["unknown"]
    non_floor_known = (
        class_areas["obstacle"]
        + class_areas["wall_ceiling"]
        + (class_areas["stairs"] if veto_stairs else 0.0)
    )
    floor_known = class_areas["floor_ground"]
    return {
        "total_area": total,
        "known_area": known_area,
        "known_frac": known_area / total,
        "non_floor_frac_of_known": non_floor_known / known_area if known_area > 0 else 0.0,
        "floor_frac_of_known": floor_known / known_area if known_area > 0 else 0.0,
    }

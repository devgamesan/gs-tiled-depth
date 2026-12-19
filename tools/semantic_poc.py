"""Isolated offline semantic mesh PoC for Issue #152.

Renders aligned RGB + expected depth + alpha directly from a trained 3DGS PLY
using the exact normalization, coordinate transform, Gaussian selection, and
camera placement used by gs_tiled_depth, runs pretrained EoMT (MIT, CVPR 2025)
semantic segmentation, verifies reprojection alignment, compares single-view
vs. multiview sparse voxel aggregation, and transfers labels to an unreduced
baseline mesh as a sidecar.

Invoke with isolated AI dependencies (do not add them to pyproject.toml):
    CUDA_VISIBLE_DEVICES=1 uv run --with transformers --with pillow --with safetensors \
        python tools/semantic_poc.py <ply> <config> <baseline_dir> <output_dir> \
        --tile 2,4,0 --tile 3,4,0 --reference tools/references/tucson.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from gs_tiled_depth.config import load_config
from gs_tiled_depth.gaussian_geometry import (
    _UP_Y_TO_Z,
    _gaussian_support_half_extents,
    _normalize_scene_bounds,
    _selection_positions,
    _sigmoid,
    _transformed_quaternions,
)
from gs_tiled_depth.meshio import load_mesh
from gs_tiled_depth.plyio import read_gaussian_ply
from gs_tiled_depth.tiling import (
    _tile_gaussian_buckets_2d,
    _tile_gaussian_buckets_3d,
    _tile_grid,
    _tile_grid_3d,
)
from gs_tiled_depth.virtual_depth import _camera_matrices, _tile_cameras, _valid_depth

CLASS_NAMES = ("unknown", "floor_ground", "wall_ceiling", "stairs", "obstacle")
CLASS_COLORS = np.asarray(
    [
        [128, 128, 128],  # unknown
        [60, 180, 75],  # floor_ground
        [70, 130, 180],  # wall_ceiling
        [255, 165, 0],  # stairs
        [230, 25, 75],  # obstacle
    ],
    dtype=np.uint8,
)
UNKNOWN_ID = 0
FLOOR_ID = 1
WALL_ID = 2
STAIRS_ID = 3
OBSTACLE_ID = 4

MODEL_LICENSES = {
    "tue-mps/coco_panoptic_eomt_small_640_2x": "MIT (DINOv2 ViT-S Apache-2.0, COCO Panoptic 133 classes)",
    "tue-mps/ade20k_semantic_eomt_large_512": "MIT (DINOv2 ViT-L Apache-2.0, ADE20K 150 classes)",
}

# Explicit token sets for coarse collision taxonomy mapping.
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
    # ADE20K labels can contain comma-separated synonyms like "floor, flooring"
    aliases = [part.strip() for part in normalized.split(",")]
    for alias in aliases:
        tokens = set(re.split(r"[\s\-_/]+", alias))
        if alias in _UNKNOWN_TOKENS or tokens & _UNKNOWN_TOKENS:
            # Avoid matching e.g. "skyscraper" (single token) or "watering can"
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
            # Guard against "floor lamp" etc. and "door"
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
            # Exclude "door" if it's a car/furniture? In ADE20K "door" is room door.
            # Keep "cabinet"/"wardrobe" as obstacle for collision safety.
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
    num_classes = max(int(k) for k in id2label) + 1
    lut = np.full(num_classes, UNKNOWN_ID, dtype=np.int32)
    grouped: dict[str, list[str]] = {name: [] for name in CLASS_NAMES}
    for idx, label in sorted((int(k), v) for k, v in id2label.items()):
        coarse = map_label_to_coarse(label)
        lut[idx] = coarse
        grouped[CLASS_NAMES[coarse]].append(f"{idx}:{label}")
    return lut, grouped


def _rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _assert_rtx_3060(device: torch.device) -> str:
    if device.type != "cuda":
        raise RuntimeError(f"Expected CUDA device, got {device}")
    name = torch.cuda.get_device_name(device)
    if "RTX 3060" not in name:
        raise RuntimeError(f"Expected RTX 3060 GPU (set CUDA_VISIBLE_DEVICES=1), got: {name}")
    return name


def _load_scene_and_tiles(ply_path: Path, config: dict, selected_tiles: list[tuple[int, ...]]):
    scene_cfg = config["scene"]
    up_axis = scene_cfg["up_axis"]
    rec = config["pipelines"]["reconstruction"]
    tiling = rec["tiling"]
    tsdf = rec["tsdf"]
    depth_cfg = rec["virtual_depth"]

    use_3d = tiling.get("mode", "2d") == "3d"
    tile_size = float(tiling["tile_size"])
    overlap = float(tiling["overlap"])
    voxel_size = float(tsdf["voxel_size"])
    anchor_center = tiling.get("grid_anchor_center")
    anchor_size = tiling.get("grid_anchor_size")

    data = read_gaussian_ply(ply_path)
    missing_dc = [name for name in ("f_dc_0", "f_dc_1", "f_dc_2") if name not in data.columns]
    if missing_dc:
        raise ValueError(
            f"PLY is missing SH DC color attributes required for RGB rendering: {missing_dc}"
        )
    has_rest = any(name.startswith("f_rest_") for name in data.columns)

    scene_min, scene_max = data.minimum, data.maximum
    norm_center, norm_scale, norm_min, norm_max = _normalize_scene_bounds(
        scene_min, scene_max, up_axis
    )
    norm_tile_size = tile_size * norm_scale
    norm_overlap = overlap * norm_scale
    norm_voxel = voxel_size * norm_scale
    coord_tf = _UP_Y_TO_Z if up_axis == "Y" else np.eye(3)

    if anchor_center is not None:
        norm_anchor_center = (
            coord_tf @ np.asarray(anchor_center, float) - norm_center
        ) * norm_scale
        norm_anchor_size = (np.abs(coord_tf) @ np.asarray(anchor_size, float)) * norm_scale
    else:
        norm_anchor_center = None
        norm_anchor_size = None

    if use_3d:
        v_tile_size = float(tiling["vertical_tile_size"])
        v_overlap = float(tiling.get("vertical_overlap", 0.0))
        v_origin = float(tiling.get("vertical_grid_origin", 0.0))
        norm_v_origin = (v_origin - norm_center[2]) * norm_scale
        if norm_anchor_center is None or norm_anchor_size is None:
            h_origin = np.floor(norm_min[:2] / norm_tile_size) * norm_tile_size
        else:
            h_origin = (
                np.round(
                    (norm_anchor_center[:2] - np.asarray((0.0, norm_anchor_size[1] / 2.0)))
                    / norm_voxel
                )
                * norm_voxel
            )
        tiles = _tile_grid_3d(
            norm_min, norm_max, norm_tile_size, v_tile_size * norm_scale, h_origin, norm_v_origin
        )
        norm_overlaps = np.asarray(
            (norm_overlap, norm_overlap, v_overlap * norm_scale), dtype=np.float64
        )
    else:
        tiles = _tile_grid(
            norm_min, norm_max, norm_tile_size, norm_voxel, norm_anchor_center, norm_anchor_size
        )
        norm_overlaps = None

    norm_pos = _selection_positions(
        data, None, coord_tf, norm_center, norm_scale, 3 if use_3d else 2
    )
    extents, eligible = _gaussian_support_half_extents(data, None, norm_scale, up_axis)
    if use_3d:
        tile_origin = np.asarray((*h_origin, norm_v_origin), dtype=np.float64)
        tile_sizes = np.asarray(
            (norm_tile_size, norm_tile_size, v_tile_size * norm_scale), dtype=np.float64
        )
        _, candidate_indices = _tile_gaussian_buckets_3d(
            norm_pos, tile_origin, tile_sizes, norm_overlaps, None, extents, eligible
        )
    else:
        first_key = next(iter(tiles))
        origin = tiles[first_key][0] - np.asarray(first_key) * norm_tile_size
        _, candidate_indices = _tile_gaussian_buckets_2d(
            norm_pos[:, 0],
            norm_pos[:, 1],
            origin,
            norm_tile_size,
            norm_overlap,
            None,
            extents,
            eligible,
        )

    del norm_pos, extents, eligible
    for key in selected_tiles:
        if key not in tiles or key not in candidate_indices:
            raise ValueError(f"Selected tile {key} has no Gaussian candidates")

    meta = {
        "up_axis": up_axis,
        "use_3d": use_3d,
        "voxel_size": voxel_size,
        "norm_voxel": norm_voxel,
        "norm_center": norm_center,
        "norm_scale": norm_scale,
        "norm_min": norm_min,
        "norm_max": norm_max,
        "coord_tf": coord_tf,
        "has_sh_rest": has_rest,
        "depth_cfg": depth_cfg,
        "tiles": tiles,
        "candidate_indices": candidate_indices,
        "input_sha256": data.source_sha256,
        "gaussian_count": data.count,
    }
    return data, meta


def _normalized_to_source(points_norm: np.ndarray, meta: dict) -> np.ndarray:
    """Convert normalized Z-up points back to original input source frame."""
    return (points_norm / meta["norm_scale"] + meta["norm_center"]) @ meta["coord_tf"]


def _source_to_normalized(points_src: np.ndarray, meta: dict) -> np.ndarray:
    return (points_src @ meta["coord_tf"].T - meta["norm_center"]) * meta["norm_scale"]


def _surface_cameras(
    points_norm: np.ndarray,
    tile_lower: np.ndarray,
    tile_upper: np.ndarray,
    meta: dict,
    reference: dict | None,
    count: int,
    resolution: tuple[int, int],
    fov_degrees: float,
):
    """Generate oblique downward-looking cameras covering both tile floor and reference region."""
    scale = meta["norm_scale"]
    # Estimate tile core center in normalized Z-up coordinates.
    pmin, pmax = points_norm.min(axis=0), points_norm.max(axis=0)
    dims = len(tile_lower)
    core_lo = pmin.copy()
    core_hi = pmax.copy()
    core_lo[:dims] = np.maximum(core_lo[:dims], tile_lower)
    core_hi[:dims] = np.minimum(core_hi[:dims], tile_upper)
    if np.any(core_hi <= core_lo):
        core_lo, core_hi = pmin, pmax
    core_xy = (core_lo[:2] + core_hi[:2]) / 2.0
    # Aim slightly above the lowest surface in the core (typical floor/ground plane).
    floor_z = float(core_lo[2] + 0.4 * scale)
    tile_target = np.asarray((core_xy[0], core_xy[1], floor_z), dtype=np.float64)
    tile_span_src = float(np.max((core_hi[:2] - core_lo[:2]) / scale))

    # Build two overview rings covering the whole tile core (floor + obstacles).
    overview_count = (
        max(8, count // 2) if (reference is not None and "views" in reference) else count
    )
    per_ring = max(4, overview_count // 2)
    r_near = max(tile_span_src * 0.48, 3.8) * scale
    r_far = max(tile_span_src * 0.72, 5.5) * scale
    cameras = []
    for ring_idx, (radius, elev_deg) in enumerate(((r_near, 24.0), (r_far, 42.0))):
        elev = math.radians(elev_deg)
        for i in range(per_ring):
            az = 2.0 * math.pi * (i + 0.5 * ring_idx) / per_ring
            offset = np.asarray(
                (
                    radius * math.cos(elev) * math.cos(az),
                    radius * math.cos(elev) * math.sin(az),
                    radius * math.sin(elev),
                ),
                dtype=np.float64,
            )
            cameras.append(_camera_matrices(tile_target + offset, tile_target))

    # Add targeted oblique views looking at the reference center (if provided).
    if reference is not None and "views" in reference:
        ref_center_norm = _source_to_normalized(
            np.asarray(reference["views"]["center"], float)[None, :], meta
        )[0]
        ref_radius_src = float(reference["views"]["radius"])
        ref_r = max(ref_radius_src * 4.5, 3.2) * scale
        ref_count = max(4, count - len(cameras))
        elev = math.radians(28.0)
        for i in range(ref_count):
            az = 2.0 * math.pi * (i + 0.25) / ref_count
            offset = np.asarray(
                (
                    ref_r * math.cos(elev) * math.cos(az),
                    ref_r * math.cos(elev) * math.sin(az),
                    ref_r * math.sin(elev),
                ),
                dtype=np.float64,
            )
            cameras.append(_camera_matrices(ref_center_norm + offset, ref_center_norm))

    diag = float(np.linalg.norm(pmax - pmin))
    near = max(0.1 * scale, 1e-4)
    far = max(diag * 2.0, r_far * 4.0)
    height = int(resolution[1])
    focal = height / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))
    return cameras, focal, near, far


def _prepare_tile_tensors(data, indices: np.ndarray, meta: dict, device: torch.device):
    src_pts = data.positions_at(indices).astype(np.float64, copy=False)
    pts_norm = ((src_pts @ meta["coord_tf"].T - meta["norm_center"]) * meta["norm_scale"]).astype(
        np.float32
    )
    scales_log = np.column_stack(
        [data.columns[f"scale_{axis}"][indices] for axis in range(3)]
    ).astype(np.float64)
    scales = (np.exp(scales_log) * meta["norm_scale"]).astype(np.float32)
    quats = _transformed_quaternions(data, indices, meta["up_axis"])
    opacity = _sigmoid(np.asarray(data.columns["opacity"][indices], dtype=np.float64)).astype(
        np.float32
    )
    sh_dc = np.column_stack([data.columns[f"f_dc_{c}"][indices] for c in range(3)]).astype(
        np.float32
    )
    sh_dc = sh_dc[:, None, :]  # (N, 1, 3) for gsplat sh_degree=0
    tensors = {
        "points_norm": pts_norm,
        "means": torch.as_tensor(pts_norm, device=device),
        "quats": torch.as_tensor(quats, device=device),
        "scales": torch.as_tensor(scales, device=device),
        "opacities": torch.as_tensor(opacity, device=device),
        "colors": torch.as_tensor(sh_dc, device=device),
    }
    return tensors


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
    keep = valid & (max_jump <= thresh)
    return keep.astype(np.float32)


def _estimate_camera_normals(
    depth: np.ndarray, intrinsic: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Estimate unit surface normals in camera space pointing toward the camera (-Z)."""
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
    # Flip toward camera ray (-pts)
    view_dir = -pts
    vlen = np.linalg.norm(view_dir, axis=-1, keepdims=True)
    vok = np.isfinite(vlen[..., 0]) & (vlen[..., 0] > 1e-8)
    flip = np.zeros((h, w), dtype=bool)
    flip[ok & vok] = np.sum(normals[ok & vok] * view_dir[ok & vok], axis=-1) < 0
    normals[flip] *= -1.0
    return normals


def _save_overlay(
    path: Path,
    rgb: np.ndarray,
    depth: np.ndarray,
    alpha: np.ndarray,
    label_map: np.ndarray,
    title: str,
):
    h, w, _ = rgb.shape
    # Normalize valid depth for display
    valid = depth > 0
    if np.any(valid):
        lo, hi = np.percentile(depth[valid], [2, 98])
        d_norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        d_vis = np.where(valid, (1.0 - d_norm) * 255.0, 0.0).astype(np.uint8)
    else:
        d_vis = np.zeros((h, w), dtype=np.uint8)
    d_rgb = np.repeat(d_vis[..., None], 3, axis=-1)
    a_rgb = np.repeat((np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8)[..., None], 3, axis=-1)
    seg_rgb = CLASS_COLORS[label_map]
    overlay = (rgb.astype(np.float32) * 0.45 + seg_rgb.astype(np.float32) * 0.55).astype(np.uint8)

    # Downscale panels to 384px for compact inspection
    panel_size = (384, 384)
    panels = [
        Image.fromarray(arr).resize(panel_size, Image.Resampling.BILINEAR)
        for arr in (rgb, d_rgb, a_rgb)
    ]
    panels.append(Image.fromarray(overlay).resize(panel_size, Image.Resampling.NEAREST))
    canvas = Image.new("RGB", (panel_size[0] * 4, panel_size[1] + 24), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for i, (panel, name) in enumerate(
        zip(panels, (f"RGB ({title})", "Depth", "Alpha", "Semantic"), strict=True)
    ):
        canvas.paste(panel, (i * panel_size[0], 24))
        draw.text((i * panel_size[0] + 6, 6), name, fill=(240, 240, 240))
    canvas.save(path)


def _colorize_mesh(mesh: trimesh.Trimesh, face_labels: np.ndarray, path: Path):
    out = mesh.copy()
    face_rgba = np.full((len(out.faces), 4), 255, dtype=np.uint8)
    face_rgba[:, :3] = CLASS_COLORS[np.clip(face_labels, 0, len(CLASS_NAMES) - 1)]
    out.visual.face_colors = face_rgba
    out.export(path)


def _verify_reprojection(
    view_records: list[dict],
    mesh: trimesh.Trimesh,
    meta: dict,
    pixel_offset: float,
    rng: np.random.Generator,
) -> dict:
    """Measure pixel->mesh distance and mesh_vertex->depth error for a given pixel-center offset."""
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
            o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
        )
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)

    backproj_dists = []
    vertex_depth_errs = []
    verts_src = np.asarray(mesh.vertices, dtype=np.float64)
    sample_v_idx = rng.choice(len(verts_src), size=min(8000, len(verts_src)), replace=False)
    verts_norm = _source_to_normalized(verts_src[sample_v_idx], meta)

    for rec in view_records:
        depth = rec["depth"]
        valid = rec["valid"] & rec["edge_ok"]
        K = rec["intrinsic"]
        w2c = rec["w2c"]
        c2w = np.linalg.inv(w2c)
        h, w = depth.shape
        v_all, u_all = np.nonzero(valid)
        if len(v_all):
            pick = rng.choice(len(v_all), size=min(1500, len(v_all)), replace=False)
            vs, us = v_all[pick], u_all[pick]
            ds = depth[vs, us]
            cam_pts = np.column_stack(
                (
                    (us + pixel_offset - K[0, 2]) * ds / K[0, 0],
                    (vs + pixel_offset - K[1, 2]) * ds / K[1, 1],
                    ds,
                    np.ones(len(ds)),
                )
            )
            pts_norm = (cam_pts @ c2w.T)[:, :3]
            pts_src = _normalized_to_source(pts_norm, meta).astype(np.float32)
            mmin, mmax = mesh.bounds[0], mesh.bounds[1]
            in_core = np.all((pts_src >= mmin) & (pts_src <= mmax), axis=1)
            pts_eval = pts_src[in_core] if np.any(in_core) else pts_src
            dists = scene.compute_distance(o3d.core.Tensor(pts_eval)).numpy()
            backproj_dists.append(dists)

        # Forward-project mesh vertices into camera
        vh = np.column_stack((verts_norm, np.ones(len(verts_norm))))
        vcam = (vh @ w2c.T)[:, :3]
        z = vcam[:, 2]
        in_front = z > 1e-4
        if np.any(in_front):
            vc = vcam[in_front]
            pu = vc[:, 0] * K[0, 0] / vc[:, 2] + K[0, 2] - pixel_offset
            pv = vc[:, 1] * K[1, 1] / vc[:, 2] + K[1, 2] - pixel_offset
            iu = np.floor(pu + 0.5).astype(int)
            iv = np.floor(pv + 0.5).astype(int)
            in_img = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
            if np.any(in_img):
                iu, iv, zc = iu[in_img], iv[in_img], vc[in_img, 2]
                ok = valid[iv, iu]
                if np.any(ok):
                    diff = np.abs(zc[ok] - depth[iv[ok], iu[ok]]) / meta["norm_scale"]
                    # Keep front-surface matches within 5 voxels to separate alignment error from occlusion
                    near_front = diff <= 5.0 * meta["voxel_size"]
                    if np.any(near_front):
                        vertex_depth_errs.append(diff[near_front])

    bp = np.concatenate(backproj_dists) if backproj_dists else np.empty(0)
    ve = np.concatenate(vertex_depth_errs) if vertex_depth_errs else np.empty(0)
    return {
        "pixel_offset": pixel_offset,
        "backproj_distance_median": float(np.median(bp)) if len(bp) else None,
        "backproj_distance_p95": float(np.percentile(bp, 95)) if len(bp) else None,
        "backproj_within_1_voxel": float(np.mean(bp <= meta["voxel_size"])) if len(bp) else None,
        "backproj_samples": int(len(bp)),
        "forward_depth_err_median": float(np.median(ve)) if len(ve) else None,
        "forward_depth_err_p95": float(np.percentile(ve, 95)) if len(ve) else None,
        "forward_matched_samples": int(len(ve)),
    }


def _aggregate_multiview_voxel_field(
    view_records: list[dict],
    meta: dict,
    pixel_offset: float,
    stride: int = 2,
) -> dict:
    """Aggregate valid per-pixel coarse probabilities into a sparse source-frame voxel grid."""
    voxel_size = meta["voxel_size"]
    num_coarse = len(CLASS_NAMES)
    # Accumulate using integer-packed voxel keys (dict of arrays via chunked unique)
    all_keys: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    all_normals: list[np.ndarray] = []
    all_views: list[np.ndarray] = []

    for view_idx, rec in enumerate(view_records):
        depth = rec["depth"]
        alpha = rec["alpha"]
        valid = rec["valid"] & rec["edge_ok"]
        coarse_probs = rec["coarse_probs"]  # (5, H, W)
        conf = rec["conf"]  # (H, W)
        cam_normals = rec["cam_normals"]
        K = rec["intrinsic"]
        c2w = np.linalg.inv(rec["w2c"])

        # Subsample regularly for bounded CPU RAM; keeps dense coverage on 768x768 -> 384x384
        sub = np.zeros_like(valid, dtype=bool)
        sub[::stride, ::stride] = True
        ys, xs = np.nonzero(valid & sub)
        if not len(ys):
            continue

        ds = depth[ys, xs]
        cam_pts = np.column_stack(
            (
                (xs + pixel_offset - K[0, 2]) * ds / K[0, 0],
                (ys + pixel_offset - K[1, 2]) * ds / K[1, 1],
                ds,
                np.ones(len(ds)),
            )
        )
        pts_norm = (cam_pts @ c2w.T)[:, :3]
        pts_src = _normalized_to_source(pts_norm, meta)

        # Ray-normal cosine weight (camera-space ray points from origin to pixel)
        ray = cam_pts[:, :3]
        ray_norm = np.linalg.norm(ray, axis=1, keepdims=True)
        ray_dir = -ray / np.maximum(ray_norm, 1e-8)
        cn = cam_normals[ys, xs]
        cos_angle = np.clip(np.sum(cn * ray_dir, axis=1), 0.05, 1.0)
        # Rotate normals back to source frame
        n_norm = cn @ c2w[:3, :3].T
        n_src = n_norm @ meta["coord_tf"]

        w = (alpha[ys, xs] * conf[ys, xs] * cos_angle).astype(np.float32)
        p = coarse_probs[:, ys, xs].T.astype(np.float32)  # (M, 5)
        keep = w > 1e-4
        if not np.any(keep):
            continue

        ijk = np.floor(pts_src[keep] / voxel_size).astype(np.int32)
        all_keys.append(ijk)
        all_scores.append(p[keep] * w[keep, None])
        all_weights.append(w[keep])
        all_normals.append(n_src[keep].astype(np.float32) * w[keep, None])
        all_views.append(np.full(int(keep.sum()), view_idx, dtype=np.int32))

    if not all_keys:
        return {
            "centers": np.empty((0, 3), dtype=np.float32),
            "scores": np.empty((0, num_coarse), dtype=np.float32),
            "weights": np.empty(0, dtype=np.float32),
            "normals": np.empty((0, 3), dtype=np.float32),
            "view_counts": np.empty(0, dtype=np.int32),
        }

    # Combine per-view deduplicated voxels first so distinct_view_count counts unique views per voxel
    keys_arr = np.concatenate(all_keys, axis=0)
    scores_arr = np.concatenate(all_scores, axis=0)
    weights_arr = np.concatenate(all_weights, axis=0)
    normals_arr = np.concatenate(all_normals, axis=0)
    views_arr = np.concatenate(all_views, axis=0)

    # Sort by (i, j, k, view_idx) via structured view
    order_view = (
        np.ascontiguousarray(np.column_stack((keys_arr, views_arr)), dtype=np.int32)
        .view([("i", np.int32), ("j", np.int32), ("k", np.int32), ("v", np.int32)])
        .ravel()
    )
    perm = np.argsort(order_view, kind="mergesort")
    keys_s = keys_arr[perm]
    scores_s = scores_arr[perm]
    weights_s = weights_arr[perm]
    normals_s = normals_arr[perm]
    views_s = views_arr[perm]

    same_voxel = np.all(keys_s[1:] == keys_s[:-1], axis=1)
    same_kv = same_voxel & (views_s[1:] == views_s[:-1])
    new_voxel = np.r_[True, ~same_voxel]
    new_kv = np.r_[True, ~same_kv]

    vox_id = np.cumsum(new_voxel) - 1
    num_vox = int(vox_id[-1]) + 1
    unique_ijk = keys_s[new_voxel]

    agg_scores = np.zeros((num_vox, num_coarse), dtype=np.float32)
    np.add.at(agg_scores, vox_id, scores_s)
    agg_weights = np.bincount(vox_id, weights=weights_s, minlength=num_vox).astype(np.float32)
    agg_normals = np.zeros((num_vox, 3), dtype=np.float32)
    np.add.at(agg_normals, vox_id, normals_s)
    nlen = np.linalg.norm(agg_normals, axis=1, keepdims=True)
    agg_normals = np.where(nlen > 1e-6, agg_normals / np.maximum(nlen, 1e-6), 0.0).astype(
        np.float32
    )
    view_counts = np.bincount(vox_id[new_kv], minlength=num_vox).astype(np.int32)
    centers = ((unique_ijk.astype(np.float64) + 0.5) * voxel_size).astype(np.float32)

    return {
        "centers": centers,
        "scores": agg_scores,
        "weights": agg_weights,
        "normals": agg_normals,
        "view_counts": view_counts,
    }


def _transfer_single_view(
    mesh: trimesh.Trimesh,
    view_records: list[dict],
    meta: dict,
    pixel_offset: float,
    min_confidence: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-view direct mesh face labeling baseline (best visible view per face)."""
    centroids_src = np.asarray(mesh.triangles_center, dtype=np.float64)
    normals_src = np.asarray(mesh.face_normals, dtype=np.float64)
    centroids_norm = _source_to_normalized(centroids_src, meta)
    normals_norm = normals_src @ meta["coord_tf"].T
    n_faces = len(centroids_src)
    best_score = np.full(n_faces, -1.0, dtype=np.float32)
    best_label = np.zeros(n_faces, dtype=np.int32)
    best_conf = np.zeros(n_faces, dtype=np.float32)
    best_view = np.full(n_faces, -1, dtype=np.int32)

    depth_tol = 1.5 * meta["norm_voxel"]
    pts_h = np.column_stack((centroids_norm, np.ones(n_faces)))

    for view_idx, rec in enumerate(view_records):
        K = rec["intrinsic"]
        w2c = rec["w2c"]
        depth = rec["depth"]
        alpha = rec["alpha"]
        valid = rec["valid"] & rec["edge_ok"]
        h, w = depth.shape
        pcam = (pts_h @ w2c.T)[:, :3]
        z = pcam[:, 2]
        in_front = z > 1e-4
        idx = np.flatnonzero(in_front)
        if not len(idx):
            continue
        pc = pcam[idx]
        pu = pc[:, 0] * K[0, 0] / pc[:, 2] + K[0, 2] - pixel_offset
        pv = pc[:, 1] * K[1, 1] / pc[:, 2] + K[1, 2] - pixel_offset
        iu = np.floor(pu + 0.5).astype(int)
        iv = np.floor(pv + 0.5).astype(int)
        in_img = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
        idx, iu, iv, pc = idx[in_img], iu[in_img], iv[in_img], pc[in_img]
        if not len(idx):
            continue
        ok = valid[iv, iu] & (np.abs(pc[:, 2] - depth[iv, iu]) <= depth_tol)
        idx, iu, iv, pc = idx[ok], iu[ok], iv[ok], pc[ok]
        if not len(idx):
            continue
        ncam = normals_norm[idx] @ w2c[:3, :3].T
        ray = -pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-8)
        cos_ang = np.abs(np.sum(ncam * ray, axis=1))
        score = (alpha[iv, iu] * cos_ang).astype(np.float32)
        better = score > best_score[idx]
        if np.any(better):
            sel = idx[better]
            best_score[sel] = score[better]
            lbl = rec["coarse_label"][iv[better], iu[better]]
            cnf = rec["conf"][iv[better], iu[better]]
            best_label[sel] = np.where(cnf >= min_confidence, lbl, UNKNOWN_ID)
            best_conf[sel] = cnf
            best_view[sel] = view_idx
    return best_label, best_conf, best_view


def _auto_surface_cameras(
    points_norm: np.ndarray,
    core_lower: np.ndarray,
    core_upper: np.ndarray,
    meta: dict,
    count: int,
    resolution: tuple[int, int],
    fov_degrees: float,
    max_camera_height_frac: float = 0.78,
):
    """Automatically place oblique cameras covering a tile/region core with no reference coordinates."""
    scale = meta["norm_scale"]
    pmin, pmax = points_norm.min(axis=0), points_norm.max(axis=0)
    core_lo = (
        np.maximum(pmin, core_lower)
        if len(core_lower) == 3
        else np.r_[np.maximum(pmin[:2], core_lower), pmin[2]]
    )
    core_hi = (
        np.minimum(pmax, core_upper)
        if len(core_upper) == 3
        else np.r_[np.minimum(pmax[:2], core_upper), pmax[2]]
    )
    if np.any(core_hi <= core_lo):
        core_lo, core_hi = pmin, pmax

    in_core = np.all((points_norm >= core_lo) & (points_norm <= core_hi), axis=1)
    sample_z = points_norm[in_core, 2] if np.count_nonzero(in_core) >= 100 else points_norm[:, 2]
    z_low = float(np.percentile(sample_z, 15)) + 0.35 * scale
    z_high = float(np.percentile(sample_z, 90))
    z_max_cam = float(core_lo[2]) + max_camera_height_frac * max(z_high - float(core_lo[2]), scale)
    z_max_cam = max(z_max_cam, z_low + 0.5 * scale)
    cx, cy = float((core_lo[0] + core_hi[0]) / 2.0), float((core_lo[1] + core_hi[1]) / 2.0)
    dx, dy = float(core_hi[0] - core_lo[0]), float(core_hi[1] - core_lo[1])
    span_src = max(dx, dy) / scale
    target = np.asarray((cx, cy, z_low), dtype=np.float64)

    # Allocate ~1/3 to inner ring, ~1/3 to outer ring, ~1/3 to 4 sub-quadrant oblique views
    total = max(12, count)
    n_quad_each = 2
    n_quad = 4 * n_quad_each
    n_rings = max(8, total - n_quad)
    n_inner = n_rings // 2
    n_outer = n_rings - n_inner

    r_inner = max(span_src * 0.45, 3.5) * scale
    r_outer = max(span_src * 0.70, 5.2) * scale
    r_quad = max(span_src * 0.35, 2.8) * scale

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
    for qi, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        q_target = np.asarray((cx + sx * 0.25 * dx, cy + sy * 0.25 * dy, z_low), dtype=np.float64)
        base_az = math.atan2(-sy, -sx)
        for j in range(n_quad_each):
            az = base_az + (j - 0.5) * math.radians(60.0) + qi * 0.0
            offset = np.asarray(
                (
                    r_quad * math.cos(elev_q) * math.cos(az),
                    r_quad * math.cos(elev_q) * math.sin(az),
                    r_quad * math.sin(elev_q),
                ),
                dtype=np.float64,
            )
            cameras.append(_clamped_cam(q_target + offset, q_target))

    diag = float(np.linalg.norm(pmax - pmin))
    near = max(0.1 * scale, 1e-4)
    far = max(diag * 2.0, r_outer * 4.0)
    height = int(resolution[1])
    focal = height / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))
    return cameras, focal, near, far


def _indoor_freespace_cameras(
    mesh: trimesh.Trimesh,
    meta: dict,
    count: int,
    resolution: tuple[int, int],
    fov_degrees: float,
    cell_size: float = 1.25,
    min_clearance: float = 0.35,
    min_ray_clearance: float = 0.65,
):
    """Place eye-level cameras in mesh-verified indoor free space (no walls/ceilings blocking lens)."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(verts),
            o3d.utility.Vector3iVector(faces),
        )
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)

    up_idx = 1 if meta["up_axis"] == "Y" else 2
    horiz_idx = [i for i in range(3) if i != up_idx]
    up_vec = np.zeros(3, dtype=np.float64)
    up_vec[up_idx] = 1.0

    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    upward = normals[:, up_idx] >= 0.7
    if not np.any(upward):
        raise RuntimeError("No upward-facing mesh faces found for indoor_freespace cameras")

    up_pts = centroids[upward]
    bins = np.floor(up_pts[:, horiz_idx] / cell_size).astype(np.int64)
    _, inv = np.unique(bins, axis=0, return_inverse=True)
    inv = inv.ravel()
    n_cells = int(inv.max()) + 1
    rep_points = []
    for cid in range(n_cells):
        c_pts = up_pts[inv == cid]
        if len(c_pts) < 5:
            continue
        target_h = float(np.percentile(c_pts[:, up_idx], 20))
        pick = int(np.argmin(np.abs(c_pts[:, up_idx] - target_h)))
        rep_points.append(c_pts[pick])

    def _find_stations(clearance_thresh: float) -> list[np.ndarray]:
        stations_out = []
        for h in (1.35, 1.85):
            if not rep_points:
                break
            starts = np.asarray(rep_points, dtype=np.float64) + up_vec * 0.1
            cand = np.asarray(rep_points, dtype=np.float64) + up_vec * h
            dists = scene.compute_distance(o3d.core.Tensor(cand.astype(np.float32))).numpy()
            rays = np.hstack((starts, np.broadcast_to(up_vec, starts.shape))).astype(np.float32)
            t_hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
            ok = (dists >= clearance_thresh) & (t_hit > (h - 0.05))
            if np.any(ok):
                stations_out.extend(cand[ok])
        return stations_out

    valid_cands = _find_stations(min_clearance)
    if len(valid_cands) < 4:
        valid_cands = _find_stations(0.25)
    if not valid_cands:
        raise RuntimeError("No free-space indoor camera positions found inside mesh")

    # Deduplicate close candidates and select well-spaced stations via greedy FPS
    cand_arr = np.asarray(valid_cands, dtype=np.float64)
    max_stations = max(6, count // 4)
    selected_idx = [0]
    min_dists = np.linalg.norm(cand_arr - cand_arr[0], axis=1)
    while len(selected_idx) < min(max_stations, len(cand_arr)):
        nxt = int(np.argmax(min_dists))
        if min_dists[nxt] < 0.4:
            break
        selected_idx.append(nxt)
        min_dists = np.minimum(min_dists, np.linalg.norm(cand_arr - cand_arr[nxt], axis=1))
    stations = cand_arr[selected_idx]

    # Build 4 downward-tilted azimuth views per station and filter by center-ray clearance
    pitch = math.radians(-22.0)
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    h0, h1 = horiz_idx
    candidates = []
    for s_idx, pos in enumerate(stations):
        for k in range(4):
            az = math.radians(k * 90.0 + (s_idx % 2) * 45.0)
            direction = np.zeros(3, dtype=np.float64)
            direction[h0] = cos_p * math.cos(az)
            direction[h1] = cos_p * math.sin(az)
            direction[up_idx] = sin_p
            ray = np.concatenate((pos, direction)).astype(np.float32).reshape(1, 6)
            t_hit = float(scene.cast_rays(o3d.core.Tensor(ray))["t_hit"].numpy()[0])
            clear = float(t_hit) if math.isfinite(t_hit) else 999.0
            if clear >= min_ray_clearance:
                candidates.append((s_idx, clear, pos, pos + direction * 2.0))

    if len(candidates) < 8:
        # Relax ray clearance slightly if chapel rooms are very narrow
        candidates = []
        for s_idx, pos in enumerate(stations):
            for k in range(4):
                az = math.radians(k * 90.0 + (s_idx % 2) * 45.0)
                direction = np.zeros(3, dtype=np.float64)
                direction[h0] = cos_p * math.cos(az)
                direction[h1] = cos_p * math.sin(az)
                direction[up_idx] = sin_p
                ray = np.concatenate((pos, direction)).astype(np.float32).reshape(1, 6)
                t_hit = float(scene.cast_rays(o3d.core.Tensor(ray))["t_hit"].numpy()[0])
                clear = float(t_hit) if math.isfinite(t_hit) else 999.0
                if clear >= 0.35:
                    candidates.append((s_idx, clear, pos, pos + direction * 2.0))

    # Balance across stations, keeping highest-clearance views up to `count`
    candidates.sort(key=lambda x: -x[1])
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
    for _, _, pos_src, tgt_src in chosen:
        pos_norm = _source_to_normalized(pos_src[None, :], meta)[0]
        tgt_norm = _source_to_normalized(tgt_src[None, :], meta)[0]
        cameras.append(_camera_matrices(pos_norm, tgt_norm))

    diag_src = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    near = max(0.08 * meta["norm_scale"], 1e-4)
    far = max(diag_src * 1.5 * meta["norm_scale"], near * 20.0)
    height = int(resolution[1])
    focal = height / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))
    print(
        f"[indoor_freespace] stations={len(stations)} candidates={len(candidates)} selected={len(cameras)}",
        flush=True,
    )
    return cameras, focal, near, far


def _transfer_multiview(
    mesh: trimesh.Trimesh,
    field: dict,
    meta: dict,
    min_views: int,
    min_confidence: float,
    radius_voxels: float = 1.5,
    normal_dot_min: float = 0.3,
    normal_weight_power: float = 0.0,
) -> dict:
    """Transfer sparse voxel semantic field to mesh faces using surface-compatible queries."""
    n_faces = len(mesh.faces)
    num_coarse = len(CLASS_NAMES)
    probs = np.zeros((n_faces, num_coarse), dtype=np.float32)
    labels = np.zeros(n_faces, dtype=np.int32)
    confs = np.zeros(n_faces, dtype=np.float32)
    weights = np.zeros(n_faces, dtype=np.float32)
    views = np.zeros(n_faces, dtype=np.int32)

    if not len(field["centers"]):
        return {
            "labels": labels,
            "confs": confs,
            "probs": probs,
            "views": views,
            "weights": weights,
        }

    centroids = np.asarray(mesh.triangles_center, dtype=np.float32)
    fnormals = np.asarray(mesh.face_normals, dtype=np.float32)
    tree = cKDTree(field["centers"])
    radius = radius_voxels * meta["voxel_size"]
    k = 8
    dists, idxs = tree.query(centroids, k=k, distance_upper_bound=radius)
    n_vox = len(field["centers"])

    valid_hit = idxs < n_vox
    safe_idx = np.where(valid_hit, idxs, 0)
    v_normals = field["normals"][safe_idx]  # (F, k, 3)
    dot = np.abs(np.sum(v_normals * fnormals[:, None, :], axis=-1))
    n_len = np.linalg.norm(v_normals, axis=-1)
    # Require normal compatibility when voxel normal is well-defined
    normal_ok = (n_len < 0.2) | (dot >= normal_dot_min)
    use = valid_hit & normal_ok
    dist_w = np.exp(-0.5 * (np.where(use, dists, 0.0) / max(meta["voxel_size"], 1e-6)) ** 2).astype(
        np.float32
    )
    if normal_weight_power > 0.0:
        ang_w = np.where(n_len < 0.2, 1.0, np.power(np.clip(dot, 0.0, 1.0), normal_weight_power))
        dist_w *= ang_w.astype(np.float32)
    dist_w *= use.astype(np.float32)

    # Accumulate voxel scores weighted by proximity
    face_scores = np.einsum("fk,fkc->fc", dist_w, field["scores"][safe_idx])
    weights = np.sum(dist_w * field["weights"][safe_idx], axis=1)
    views = np.max(np.where(use, field["view_counts"][safe_idx], 0), axis=1).astype(np.int32)

    total = face_scores.sum(axis=1)
    has_score = total > 1e-6
    probs[has_score] = face_scores[has_score] / total[has_score, None]
    # Argmax over valid classes 1..4 (ignore unknown bucket when deciding dominant semantic label)
    valid_probs = probs[:, 1:]
    valid_sum = valid_probs.sum(axis=1)
    best_cls = np.argmax(valid_probs, axis=1) + 1
    best_conf = np.where(
        valid_sum > 1e-6, valid_probs.max(axis=1) / np.maximum(valid_sum, 1e-6), 0.0
    )
    # Also scale reliability by non-unknown mass
    effective_conf = best_conf * valid_sum
    accepted = has_score & (views >= min_views) & (effective_conf >= min_confidence)
    labels[accepted] = best_cls[accepted]
    confs = effective_conf.astype(np.float32)
    return {
        "labels": labels,
        "confs": confs,
        "probs": probs,
        "views": views,
        "weights": weights.astype(np.float32),
    }


def _class_histogram(labels: np.ndarray, areas: np.ndarray) -> dict:
    total_n = max(len(labels), 1)
    total_a = float(areas.sum()) if len(areas) else 1.0
    out = {}
    for cid, name in enumerate(CLASS_NAMES):
        mask = labels == cid
        out[name] = {
            "faces": int(mask.sum()),
            "face_frac": float(mask.sum() / total_n),
            "area_frac": float(areas[mask].sum() / total_a) if total_a > 0 else 0.0,
        }
    return out


def _region_metrics(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    confs: np.ndarray,
    views: np.ndarray | None,
    reference: dict,
    voxel_size: float = 0.05,
) -> dict:
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    pad = 2.0 * voxel_size
    result = {}
    for reg in reference.get("regions", []):
        lo, hi = np.asarray(reg["bounds"][0], float), np.asarray(reg["bounds"][1], float)
        inside = np.all((centroids >= lo) & (centroids <= hi), axis=1)
        entry = {
            "reference_label": reg["label"],
            "faces": int(inside.sum()),
            "classes": _class_histogram(labels[inside], areas[inside]) if np.any(inside) else {},
            "mean_conf": float(confs[inside].mean()) if np.any(inside) else None,
        }
        if views is not None:
            entry["mean_views"] = float(views[inside].mean()) if np.any(inside) else None
        if not np.any(inside):
            exp_in = np.all((centroids >= lo - pad) & (centroids <= hi + pad), axis=1)
            entry["faces_expanded_2v"] = int(exp_in.sum())
            if np.any(exp_in):
                entry["classes_expanded_2v"] = _class_histogram(labels[exp_in], areas[exp_in])
                entry["mean_conf_expanded_2v"] = float(confs[exp_in].mean())
        result[reg["id"]] = entry
    return result


def _seam_consistency(
    mesh: trimesh.Trimesh, labels: np.ndarray, seam_x: float, voxel_size: float
) -> dict:
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    band = voxel_size * 2.0
    left = np.flatnonzero((centroids[:, 0] >= seam_x - band) & (centroids[:, 0] < seam_x))
    right = np.flatnonzero((centroids[:, 0] >= seam_x) & (centroids[:, 0] <= seam_x + band))
    if not len(left) or not len(right):
        return {"left_faces": int(len(left)), "right_faces": int(len(right)), "agreement": None}
    tree = cKDTree(centroids[right])
    dists, nn = tree.query(centroids[left], distance_upper_bound=voxel_size * 2.5)
    matched = dists < np.inf
    if not np.any(matched):
        return {
            "left_faces": int(len(left)),
            "right_faces": int(len(right)),
            "matched_pairs": 0,
            "agreement": None,
        }
    l_lbl = labels[left[matched]]
    r_lbl = labels[right[nn[matched]]]
    both_known = (l_lbl != UNKNOWN_ID) & (r_lbl != UNKNOWN_ID)
    return {
        "seam_x": seam_x,
        "left_faces": int(len(left)),
        "right_faces": int(len(right)),
        "matched_pairs": int(matched.sum()),
        "agreement_all": float(np.mean(l_lbl == r_lbl)),
        "both_known_pairs": int(both_known.sum()),
        "agreement_both_known": float(np.mean(l_lbl[both_known] == r_lbl[both_known]))
        if np.any(both_known)
        else None,
    }


def _load_eomt(model_id: str, device: torch.device, dtype_name: str):
    from transformers import AutoImageProcessor, EomtForUniversalSegmentation

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map[dtype_name]
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = EomtForUniversalSegmentation.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    commit = getattr(model.config, "_commit_hash", None)
    if commit is None:
        try:
            from huggingface_hub import model_info

            commit = model_info(model_id).sha
        except Exception:
            commit = None
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    return processor, model, dtype, commit, id2label


@torch.inference_mode()
def _infer_view(
    processor,
    model,
    dtype,
    device,
    rgb_u8: np.ndarray,
    coarse_lut: np.ndarray,
    bg_mask: np.ndarray | None,
    bg_composite: str,
):
    img_arr = rgb_u8.copy()
    if bg_composite == "gray" and bg_mask is not None:
        img_arr[bg_mask] = 128
    image = Image.fromarray(img_arr)
    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
    extra = {k: v for k, v in inputs.items() if k != "pixel_values"}
    t0 = time.perf_counter()
    outputs = model(pixel_values=pixel_values, **extra)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    h, w, _ = rgb_u8.shape
    post = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[(h, w)], return_segmentation_scores=True
    )[0]
    scores = post.segmentation_scores.float()  # (C, H, W), non-negative
    coarse_scores = torch.zeros((len(CLASS_NAMES), h, w), dtype=torch.float32, device=scores.device)
    lut_t = torch.as_tensor(coarse_lut, dtype=torch.long, device=scores.device)
    num_c = min(scores.shape[0], lut_t.shape[0])
    coarse_scores.index_add_(0, lut_t[:num_c], scores[:num_c])
    total = coarse_scores.sum(dim=0, keepdim=True)
    coarse_probs = coarse_scores / torch.clamp(total, min=1e-6)
    valid_probs = coarse_probs[1:]
    valid_sum = valid_probs.sum(dim=0)
    best_rel_prob, best_idx = valid_probs.max(dim=0)
    coarse_label = (best_idx + 1).to(torch.int32)
    coarse_label = torch.where(valid_sum > 1e-4, coarse_label, torch.zeros_like(coarse_label))
    conf = best_rel_prob  # max coarse class probability in [0, 1]
    fine_label = scores.argmax(dim=0).to(torch.int32)
    return (
        coarse_probs.cpu().numpy(),
        coarse_label.cpu().numpy(),
        conf.cpu().numpy(),
        fine_label.cpu().numpy(),
        elapsed,
    )


def _run_view_mode(
    view_mode: str,
    data,
    meta: dict,
    selected_tiles: list[tuple[int, ...]],
    mesh: trimesh.Trimesh,
    reference: dict | None,
    processor,
    model,
    dtype,
    coarse_lut: np.ndarray,
    id2label: dict[int, str],
    device: torch.device,
    args,
    out_dir: Path,
) -> dict:
    from gsplat import rasterization

    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = out_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    depth_cfg = meta["depth_cfg"]
    width, height = map(int, depth_cfg["resolution"])
    fov_degrees = float(depth_cfg["vertical_fov_degrees"])
    alpha_threshold = float(depth_cfg["min_alpha"])
    camera_margin = float(depth_cfg["camera_margin"])
    clip_radius_factor = float(depth_cfg["clip_radius_factor"])
    views_count = int(depth_cfg["views"])

    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    render_seconds = 0.0
    infer_seconds = 0.0
    view_records = []

    if view_mode in ("auto_surface", "indoor_freespace") and args.render_all_selected_gaussians:
        union_idx = np.unique(
            np.concatenate([meta["candidate_indices"][k] for k in selected_tiles])
        )
        lo_all = np.min([meta["tiles"][k][0] for k in selected_tiles], axis=0)
        hi_all = np.max([meta["tiles"][k][1] for k in selected_tiles], axis=0)
        render_jobs = [(tuple(-1 for _ in selected_tiles[0]), lo_all, hi_all, union_idx)]
    else:
        render_jobs = [
            (k, meta["tiles"][k][0], meta["tiles"][k][1], meta["candidate_indices"][k])
            for k in selected_tiles
        ]

    for tile_key, lower, upper, indices in render_jobs:
        render_lower = np.maximum(lower, meta["norm_min"][: len(lower)])
        render_upper = np.minimum(upper, meta["norm_max"][: len(upper)])
        tensors = _prepare_tile_tensors(data, indices, meta, device)

        if view_mode == "fibonacci":
            cameras, focal, near, far = _tile_cameras(
                tensors["points_norm"],
                render_lower,
                render_upper,
                views_count,
                (width, height),
                fov_degrees,
                camera_margin,
                clip_radius_factor,
            )
        elif view_mode == "indoor_freespace":
            cameras, focal, near, far = _indoor_freespace_cameras(
                mesh,
                meta,
                args.surface_views,
                (width, height),
                fov_degrees,
            )
        elif view_mode == "auto_surface":
            cameras, focal, near, far = _auto_surface_cameras(
                tensors["points_norm"],
                render_lower,
                render_upper,
                meta,
                args.surface_views,
                (width, height),
                fov_degrees,
                max_camera_height_frac=args.max_camera_height_frac,
            )
        else:
            cameras, focal, near, far = _surface_cameras(
                tensors["points_norm"],
                render_lower,
                render_upper,
                meta,
                reference,
                args.surface_views,
                (width, height),
                fov_degrees,
            )

        if args.max_views is not None:
            cameras = cameras[: args.max_views]

        intrinsic_matrix = np.asarray(
            ((focal, 0.0, width / 2.0), (0.0, focal, height / 2.0), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        intrinsics_gpu = torch.as_tensor(
            intrinsic_matrix, dtype=torch.float32, device=device
        ).unsqueeze(0)

        for view_idx, (_, w2c) in enumerate(cameras):
            camera_tensor = torch.as_tensor(w2c, dtype=torch.float32, device=device).unsqueeze(0)
            t0 = time.perf_counter()
            with torch.inference_mode():
                rendered, alpha, _ = rasterization(
                    means=tensors["means"],
                    quats=tensors["quats"],
                    scales=tensors["scales"],
                    opacities=tensors["opacities"],
                    colors=tensors["colors"],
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
            torch.cuda.synchronize(device)
            render_seconds += time.perf_counter() - t0

            rgb_f = rendered[0, ..., :3].clamp(0.0, 1.0)
            depth_t = rendered[0, ..., 3]
            alpha_t = alpha[0, ..., 0]
            valid_t = _valid_depth(depth_t, alpha_t, near, far, alpha_threshold)

            rgb_u8 = (rgb_f.cpu().numpy() * 255.0).round().astype(np.uint8)
            depth_np = torch.where(valid_t, depth_t, 0.0).cpu().numpy().astype(np.float32)
            alpha_np = alpha_t.cpu().numpy().astype(np.float32)
            valid_np = valid_t.cpu().numpy()
            edge_w = _depth_edge_weight(
                depth_np, valid_np, meta["norm_voxel"], args.depth_edge_rel, args.depth_edge_voxels
            )
            edge_ok = edge_w > 0.5
            cam_normals = _estimate_camera_normals(depth_np, intrinsic_matrix, valid_np)

            coarse_probs, coarse_label, conf, fine_label, dt_inf = _infer_view(
                processor,
                model,
                dtype,
                device,
                rgb_u8,
                coarse_lut,
                alpha_np < alpha_threshold,
                args.bg_composite,
            )
            infer_seconds += dt_inf

            if view_idx % max(1, len(cameras) // 4) == 0:
                tile_tag = "_".join(map(str, tile_key))
                _save_overlay(
                    overlay_dir / f"tile_{tile_tag}_view_{view_idx:03d}.png",
                    rgb_u8,
                    depth_np,
                    alpha_np,
                    coarse_label,
                    f"{tile_tag} v{view_idx}",
                )

            view_records.append(
                {
                    "tile": tile_key,
                    "view_idx": view_idx,
                    "intrinsic": intrinsic_matrix,
                    "w2c": w2c,
                    "depth": depth_np,
                    "alpha": alpha_np,
                    "valid": valid_np,
                    "edge_ok": edge_ok,
                    "cam_normals": cam_normals,
                    "coarse_probs": coarse_probs,
                    "coarse_label": coarse_label,
                    "conf": conf,
                    "fine_label": fine_label,
                }
            )
        del tensors

    rng = np.random.default_rng(152)
    reproj_half = _verify_reprojection(view_records, mesh, meta, 0.5, rng)
    reproj_zero = _verify_reprojection(view_records, mesh, meta, 0.0, rng)

    t_agg = time.perf_counter()
    single_lbl, single_conf, single_view = _transfer_single_view(
        mesh, view_records, meta, 0.5, args.min_confidence
    )
    field = _aggregate_multiview_voxel_field(view_records, meta, 0.5, stride=args.pixel_stride)
    multi = _transfer_multiview(
        mesh,
        field,
        meta,
        args.min_views_multiview,
        args.min_confidence,
        radius_voxels=args.transfer_radius_voxels,
        normal_dot_min=args.transfer_normal_dot,
        normal_weight_power=args.normal_weight_power,
    )
    agg_seconds = time.perf_counter() - t_agg

    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    np.savez_compressed(
        out_dir / "sidecar_faces.npz",
        single_label=single_lbl,
        single_conf=single_conf,
        single_view=single_view,
        multi_label=multi["labels"],
        multi_conf=multi["confs"],
        multi_probs=multi["probs"],
        multi_views=multi["views"],
        multi_weight=multi["weights"],
        face_centroids=np.asarray(mesh.triangles_center, dtype=np.float32),
    )
    _colorize_mesh(mesh, single_lbl, out_dir / "semantic_single.ply")
    _colorize_mesh(mesh, multi["labels"], out_dir / "semantic_multi.ply")

    valid_pixel_frac = (
        float(np.mean([r["valid"].mean() for r in view_records])) if view_records else 0.0
    )
    edge_kept_frac = (
        float(np.mean([r["edge_ok"].sum() / max(int(r["valid"].sum()), 1) for r in view_records]))
        if view_records
        else 0.0
    )

    # Top-15 fine class predictions across valid pixels
    fine_counts = np.zeros(len(coarse_lut), dtype=np.int64)
    for rec in view_records:
        vals = rec["fine_label"][rec["valid"]]
        if len(vals):
            fine_counts += np.bincount(vals, minlength=len(coarse_lut))[: len(coarse_lut)]
    total_valid_px = int(fine_counts.sum())
    top_fine = []
    if total_valid_px > 0:
        for cid in np.argsort(fine_counts)[::-1][:15]:
            if fine_counts[cid] == 0:
                break
            top_fine.append(
                {
                    "id": int(cid),
                    "label": id2label.get(int(cid), f"class_{cid}"),
                    "coarse": CLASS_NAMES[int(coarse_lut[cid])],
                    "pixel_frac": float(fine_counts[cid] / total_valid_px),
                }
            )

    summary = {
        "view_mode": view_mode,
        "num_views_total": len(view_records),
        "valid_pixel_fraction": valid_pixel_frac,
        "depth_edge_kept_fraction": edge_kept_frac,
        "top_fine_classes": top_fine,
        "sparse_voxel_count": int(len(field["centers"])),
        "reprojection_offset_0.5": reproj_half,
        "reprojection_offset_0.0": reproj_zero,
        "mesh_faces": int(len(mesh.faces)),
        "single_view_histogram": _class_histogram(single_lbl, areas),
        "multiview_histogram": _class_histogram(multi["labels"], areas),
        "single_view_mean_conf": float(single_conf[single_lbl != UNKNOWN_ID].mean())
        if np.any(single_lbl != UNKNOWN_ID)
        else None,
        "multiview_mean_conf": float(multi["confs"][multi["labels"] != UNKNOWN_ID].mean())
        if np.any(multi["labels"] != UNKNOWN_ID)
        else None,
        "multiview_mean_views_observed": float(multi["views"][multi["views"] > 0].mean())
        if np.any(multi["views"] > 0)
        else None,
        "timing_seconds": {
            "render_rgb_ed": render_seconds,
            "semantic_inference": infer_seconds,
            "aggregate_and_transfer": agg_seconds,
            "total": time.perf_counter() - t_start,
        },
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(device) / 1024**2),
        "peak_rss_mib": _rss_mib(),
    }

    if reference is not None:
        summary["regions_single_view"] = _region_metrics(
            mesh, single_lbl, single_conf, None, reference, meta["voxel_size"]
        )
        summary["regions_multiview"] = _region_metrics(
            mesh, multi["labels"], multi["confs"], multi["views"], reference, meta["voxel_size"]
        )
        if len(selected_tiles) > 1 and "tucson" in reference.get("scene", ""):
            summary["seam_single_view"] = _seam_consistency(
                mesh, single_lbl, 5.88958, meta["voxel_size"]
            )
            summary["seam_multiview"] = _seam_consistency(
                mesh, multi["labels"], 5.88958, meta["voxel_size"]
            )

    disk_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    summary["disk_bytes"] = int(disk_bytes)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[{view_mode}] done: views={len(view_records)} voxels={len(field['centers']):,} "
        f"render={render_seconds:.1f}s infer={infer_seconds:.1f}s "
        f"vram={summary['peak_vram_mib']:.0f}MiB rss={summary['peak_rss_mib']:.0f}MiB",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply_path", type=Path)
    parser.add_argument("config_path", type=Path)
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--tile", action="append", required=True)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--model", default="tue-mps/coco_panoptic_eomt_small_640_2x")
    parser.add_argument(
        "--view-mode",
        choices=("fibonacci", "surface", "auto_surface", "indoor_freespace", "both"),
        default="both",
    )
    parser.add_argument("--render-all-selected-gaussians", action="store_true")
    parser.add_argument("--transfer-radius-voxels", type=float, default=1.5)
    parser.add_argument("--transfer-normal-dot", type=float, default=0.3)
    parser.add_argument("--normal-weight-power", type=float, default=0.0)
    parser.add_argument("--max-camera-height-frac", type=float, default=0.78)
    parser.add_argument("--max-views", type=int, default=None)
    parser.add_argument("--surface-views", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--min-views-multiview", type=int, default=2)
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--depth-edge-rel", type=float, default=0.03)
    parser.add_argument("--depth-edge-voxels", type=float, default=2.0)
    parser.add_argument("--pixel-stride", type=int, default=2)
    parser.add_argument("--bg-composite", choices=("none", "gray"), default="gray")
    args = parser.parse_args()

    device = torch.device(args.device)
    gpu_name = _assert_rtx_3060(device)
    selected_tiles = [tuple(map(int, k.split(","))) for k in args.tile]
    config = load_config(args.config_path)
    reference = json.loads(args.reference.read_text()) if args.reference is not None else None

    baseline_ply = args.baseline_dir / "stitched.ply"
    if not baseline_ply.exists():
        raise FileNotFoundError(f"Expected unreduced baseline mesh at {baseline_ply}")
    mesh = load_mesh(baseline_ply)

    print(
        f"GPU: {gpu_name} | model: {args.model} | tiles: {selected_tiles} | faces: {len(mesh.faces):,}",
        flush=True,
    )
    data, meta = _load_scene_and_tiles(args.ply_path, config, selected_tiles)
    processor, model, dtype, commit, id2label = _load_eomt(args.model, device, args.dtype)
    coarse_lut, grouped_labels = build_coarse_mapping(id2label)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "gpu": gpu_name,
        "model": args.model,
        "model_commit": commit,
        "model_license": MODEL_LICENSES.get(args.model, "check model card"),
        "dtype": args.dtype,
        "input_ply": str(args.ply_path),
        "input_sha256": meta["input_sha256"],
        "has_sh_rest": meta["has_sh_rest"],
        "up_axis": meta["up_axis"],
        "voxel_size": meta["voxel_size"],
        "selected_tiles": selected_tiles,
        "baseline_dir": str(args.baseline_dir),
        "baseline_sha256": hashlib.sha256(baseline_ply.read_bytes()).hexdigest(),
        "config_path": str(args.config_path),
        "coarse_mapping": grouped_labels,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "command": sys.argv,
    }
    modes = ("fibonacci", "surface") if args.view_mode == "both" else (args.view_mode,)
    results = {}
    for mode in modes:
        results[mode] = _run_view_mode(
            mode,
            data,
            meta,
            selected_tiles,
            mesh,
            reference,
            processor,
            model,
            dtype,
            coarse_lut,
            id2label,
            device,
            args,
            args.output_dir / mode,
        )
    run_meta["results"] = results
    (args.output_dir / "run_summary.json").write_text(json.dumps(run_meta, indent=2))
    print("Saved:", args.output_dir / "run_summary.json", flush=True)


if __name__ == "__main__":
    main()

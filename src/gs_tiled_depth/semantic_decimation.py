"""Semantic-aware, tolerance-controlled mesh decimation with patch validation."""

from __future__ import annotations

import gc
import time
from collections import Counter
from typing import Any

import numpy as np
import trimesh
from numba import njit
from scipy.spatial import cKDTree

from ._partition import _assign_partitions, _shared_vertices
from ._replay import _neighbors, _preserves_surface, _safe, _used_indices, native_roots
from ._simplification import topology_with_boundary
from .console import log as log_message
from .mesh_validation import validate_mesh_topology

CLASS_NAMES_DECIMATION: tuple[str, ...] = (
    "floor",
    "stairs",
    "ramp",
    "wall",
    "obstacle",
    "unknown",
    "ceiling",
)
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES_DECIMATION)}
UNKNOWN_CLASS_ID = CLASS_TO_ID["unknown"]

DEFAULT_CLASS_TOLERANCES_M: dict[str, float] = {
    "floor": 0.005,
    "stairs": 0.005,
    "ramp": 0.005,
    "wall": 0.015,
    "obstacle": 0.010,
    "unknown": 0.015,
    "ceiling": 0.030,
}

_MAX_EXACT_MERGED_VERTICES = 64
_FACE_CLASS_BATCH = 500_000
_THIN_RAY_BATCH = 100_000
_QUERY_BATCH = 20_000
_FLOAT32_QUANT_EPS = 1e-6


def default_tolerance_decimation_settings() -> dict[str, Any]:
    """Return default settings for semantic-aware tolerance-based decimation."""
    return {
        "global_max_error_m": 0.030,
        "class_tolerances_m": dict(DEFAULT_CLASS_TOLERANCES_M),
        "feature_angle_degrees": 60.0,
        "max_normal_deviation_degrees": 30.0,
        "thin_obstacle_thickness_m": 0.04,
        "min_confidence": 0.5,
        "min_views": 2,
        "patch_target_faces": 50_000,
        "validation_samples_per_patch": 4096,
        "check_self_intersections": False,
    }


def _resolve_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    defaults = default_tolerance_decimation_settings()
    if not settings:
        return defaults
    merged = dict(defaults)
    for key, value in settings.items():
        if key == "class_tolerances_m" and isinstance(value, dict):
            cls_tol = dict(DEFAULT_CLASS_TOLERANCES_M)
            cls_tol.update({str(k): float(v) for k, v in value.items()})
            merged["class_tolerances_m"] = cls_tol
        else:
            merged[key] = value
    return merged


def _validate_meters_per_unit(meters_per_unit: float | None) -> float:
    if (
        meters_per_unit is None
        or isinstance(meters_per_unit, bool)
        or not isinstance(meters_per_unit, (int, float))
    ):
        raise ValueError("scene.meters_per_unit must be confirmed (finite positive number)")
    value = float(meters_per_unit)
    if not (np.isfinite(value) and value > 0.0):
        raise ValueError(f"scene.meters_per_unit must be a finite positive number, got {value}")
    return value


def _face_normals_and_centers(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unit face normals, face areas, and centroids."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    safe = np.where(dbl_area > 1e-30, dbl_area, 1.0)
    normals = np.where((dbl_area > 1e-30)[:, None], cross / safe[:, None], 0.0)
    areas = 0.5 * dbl_area
    centers = (v0 + v1 + v2) / 3.0
    return normals, areas, centers


def resolve_face_classes(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    up_axis: str = "Z",
    semantic_data: dict[str, Any] | None = None,
    min_confidence: float = 0.5,
    min_views: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Map coarse semantic sidecar labels to decimation tolerance classes conservatively."""
    from .semantic_inference import FLOOR_ID, OBSTACLE_ID, STAIRS_ID, WALL_ID

    n_faces = len(faces)
    class_ids = np.full(n_faces, UNKNOWN_CLASS_ID, dtype=np.int8)
    if n_faces == 0:
        return class_ids, {
            "semantics_available": False,
            "unknown_face_ratio": 0.0,
            "uncertain_face_count": 0,
            "ceiling_candidates": 0,
            "ceiling_accepted": 0,
            "ceiling_rejected_as_wall": 0,
            "ramp_faces": 0,
            "class_face_counts": {name: 0 for name in CLASS_NAMES_DECIMATION},
        }

    labels_raw = None if semantic_data is None else semantic_data.get("labels")
    if labels_raw is None or len(labels_raw) != n_faces:
        return class_ids, {
            "semantics_available": False,
            "unknown_face_ratio": 1.0,
            "uncertain_face_count": n_faces,
            "ceiling_candidates": 0,
            "ceiling_accepted": 0,
            "ceiling_rejected_as_wall": 0,
            "ramp_faces": 0,
            "class_face_counts": {
                name: (n_faces if name == "unknown" else 0) for name in CLASS_NAMES_DECIMATION
            },
        }

    labels = np.asarray(labels_raw)
    conf_raw = semantic_data.get("confidences") if semantic_data is not None else None
    views_raw = semantic_data.get("views") if semantic_data is not None else None
    if conf_raw is not None and len(conf_raw) == n_faces:
        confidences = np.asarray(conf_raw, dtype=np.float32)
    else:
        confidences = np.zeros(n_faces, dtype=np.float32)
    if views_raw is not None and len(views_raw) == n_faces:
        views = np.asarray(views_raw, dtype=np.int32)
    else:
        views = np.zeros(n_faces, dtype=np.int32)

    certain = (confidences >= float(min_confidence)) & (views >= int(min_views))
    uncertain_count = int(np.count_nonzero(~certain))

    up_axis_idx = 1 if up_axis == "Y" else 2
    dot_up = np.empty(n_faces, dtype=np.float32)
    heights = np.empty(n_faces, dtype=np.float32)
    for start in range(0, n_faces, _FACE_CLASS_BATCH):
        stop = min(start + _FACE_CLASS_BATCH, n_faces)
        f_b = faces[start:stop]
        v0 = vertices[f_b[:, 0]]
        v1 = vertices[f_b[:, 1]]
        v2 = vertices[f_b[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        dbl_area = np.linalg.norm(cross, axis=1)
        safe = np.where(dbl_area > 1e-30, dbl_area, 1.0)
        dot_up[start:stop] = np.where(dbl_area > 1e-30, cross[:, up_axis_idx] / safe, 0.0).astype(
            np.float32
        )
        heights[start:stop] = (
            (v0[:, up_axis_idx] + v1[:, up_axis_idx] + v2[:, up_axis_idx]) / 3.0
        ).astype(np.float32)

    abs_dot_up = np.clip(np.abs(dot_up), 0.0, 1.0)
    slope_deg = np.degrees(np.arccos(abs_dot_up))
    median_height = float(np.median(heights))

    # Floor vs ramp
    is_floor_label = certain & (labels == FLOOR_ID)
    is_ramp = is_floor_label & (slope_deg > 10.0) & (slope_deg <= 45.0)
    is_floor = is_floor_label & ~is_ramp
    class_ids[is_floor] = CLASS_TO_ID["floor"]
    class_ids[is_ramp] = CLASS_TO_ID["ramp"]

    # Stairs and obstacle
    class_ids[certain & (labels == STAIRS_ID)] = CLASS_TO_ID["stairs"]
    class_ids[certain & (labels == OBSTACLE_ID)] = CLASS_TO_ID["obstacle"]

    # Wall vs conservative ceiling: only downward-facing horizontal surfaces above median height
    is_wall_label = certain & (labels == WALL_ID)
    cos30 = float(np.cos(np.deg2rad(30.0)))
    ceiling_candidate = is_wall_label & (abs_dot_up >= cos30)
    is_ceiling = ceiling_candidate & (dot_up <= -cos30) & (heights > median_height)
    is_wall = is_wall_label & ~is_ceiling
    class_ids[is_wall] = CLASS_TO_ID["wall"]
    class_ids[is_ceiling] = CLASS_TO_ID["ceiling"]

    counts = np.bincount(class_ids.astype(np.int64), minlength=len(CLASS_NAMES_DECIMATION))
    class_face_counts = {name: int(counts[idx]) for idx, name in enumerate(CLASS_NAMES_DECIMATION)}
    return class_ids, {
        "semantics_available": True,
        "unknown_face_ratio": float(counts[UNKNOWN_CLASS_ID]) / n_faces,
        "uncertain_face_count": uncertain_count,
        "ceiling_candidates": int(np.count_nonzero(ceiling_candidate)),
        "ceiling_accepted": int(np.count_nonzero(is_ceiling)),
        "ceiling_rejected_as_wall": int(np.count_nonzero(ceiling_candidate & ~is_ceiling)),
        "ramp_faces": int(np.count_nonzero(is_ramp)),
        "class_face_counts": class_face_counts,
    }


def _detect_feature_and_class_boundary_vertices(
    faces: np.ndarray,
    face_normals: np.ndarray,
    class_ids: np.ndarray,
    vertex_count: int,
    feature_angle_degrees: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify vertices on sharp feature edges and semantic class boundaries."""
    n_faces = len(faces)
    feature_verts = np.zeros(vertex_count, dtype=bool)
    semantic_boundary_verts = np.zeros(vertex_count, dtype=bool)
    if n_faces < 2:
        return feature_verts, semantic_boundary_verts

    cos_threshold = float(np.cos(np.deg2rad(feature_angle_degrees)))
    u_arr = np.empty(n_faces * 3, dtype=np.int64)
    v_arr = np.empty(n_faces * 3, dtype=np.int64)
    f_arr = np.empty(n_faces * 3, dtype=np.int64)
    for edge_idx, (c0, c1) in enumerate(((0, 1), (1, 2), (2, 0))):
        sl = slice(edge_idx * n_faces, (edge_idx + 1) * n_faces)
        a = faces[:, c0].astype(np.int64, copy=False)
        b = faces[:, c1].astype(np.int64, copy=False)
        forward = a < b
        u_arr[sl] = np.where(forward, a, b)
        v_arr[sl] = np.where(forward, b, a)
        f_arr[sl] = np.arange(n_faces, dtype=np.int64)

    if vertex_count <= np.iinfo(np.uint32).max:
        keys = (u_arr.astype(np.uint64) << np.uint64(32)) | v_arr.astype(np.uint64)
        order = np.argsort(keys, kind="quicksort")
        keys_s = keys[order]
        same = keys_s[1:] == keys_s[:-1]
    else:
        order = np.lexsort((v_arr, u_arr))
        same = (u_arr[order][1:] == u_arr[order][:-1]) & (v_arr[order][1:] == v_arr[order][:-1])

    pair_idx = np.flatnonzero(same)
    if not len(pair_idx):
        return feature_verts, semantic_boundary_verts

    u_s = u_arr[order]
    v_s = v_arr[order]
    f_s = f_arr[order]
    f0 = f_s[pair_idx]
    f1 = f_s[pair_idx + 1]
    pu = u_s[pair_idx]
    pv = v_s[pair_idx]

    diff_class = class_ids[f0] != class_ids[f1]
    if np.any(diff_class):
        semantic_boundary_verts[pu[diff_class]] = True
        semantic_boundary_verts[pv[diff_class]] = True

    dots = np.einsum("ij,ij->i", face_normals[f0], face_normals[f1])
    sharp = dots < cos_threshold
    if np.any(sharp):
        feature_verts[pu[sharp]] = True
        feature_verts[pv[sharp]] = True

    return feature_verts, semantic_boundary_verts


def _detect_thin_obstacle_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    face_centers: np.ndarray,
    thickness_units: float,
) -> tuple[np.ndarray, int]:
    """Protect vertices belonging to thin two-sided obstacles via short inward raycasts."""
    vertex_count = len(vertices)
    thin_verts = np.zeros(vertex_count, dtype=bool)
    n_faces = len(faces)
    if thickness_units <= 0.0 or n_faces < 2:
        return thin_verts, 0

    import open3d as o3d

    origin = np.mean(vertices, axis=0)
    shifted_v = np.ascontiguousarray(vertices - origin, dtype=np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(shifted_v, dtype=o3d.core.Dtype.Float32),
        o3d.core.Tensor(
            np.ascontiguousarray(faces, dtype=np.uint32),
            dtype=o3d.core.Dtype.UInt32,
        ),
    )

    eps = max(1e-5, float(thickness_units) * 0.01)
    thin_faces = np.zeros(n_faces, dtype=bool)
    n_norm = np.linalg.norm(face_normals, axis=1)
    valid = n_norm > 0.5
    centers_shifted = face_centers - origin

    for start in range(0, n_faces, _THIN_RAY_BATCH):
        stop = min(start + _THIN_RAY_BATCH, n_faces)
        batch_valid = valid[start:stop]
        if not np.any(batch_valid):
            continue
        local_idx = np.flatnonzero(batch_valid)
        f_idx = local_idx + start
        n_b = face_normals[f_idx]
        ray_orig = (centers_shifted[f_idx] - eps * n_b).astype(np.float32)
        ray_dir = (-n_b).astype(np.float32)
        rays = np.ascontiguousarray(np.concatenate((ray_orig, ray_dir), axis=1), dtype=np.float32)
        hits = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
        t_hit = hits["t_hit"].numpy()
        prim_n = hits["primitive_normals"].numpy()
        prim_id = hits["primitive_ids"].numpy()
        opp_dot = np.einsum("ij,ij->i", prim_n, n_b.astype(np.float32))
        is_thin = (
            np.isfinite(t_hit)
            & (t_hit > eps * 0.5)
            & (t_hit <= float(thickness_units))
            & (prim_id != f_idx.astype(np.uint32))
            & (opp_dot <= -0.8)
        )
        if np.any(is_thin):
            thin_faces[f_idx[is_thin]] = True

    thin_face_count = int(np.count_nonzero(thin_faces))
    if thin_face_count:
        thin_verts[faces[thin_faces].ravel()] = True
    return thin_verts, thin_face_count


def _seam_locked_vertices(
    vertices: np.ndarray,
    seam_planes: dict[int, np.ndarray] | None,
    seam_tolerance: float,
) -> np.ndarray:
    locked = np.zeros(len(vertices), dtype=bool)
    if not seam_planes:
        return locked
    tol = max(0.0, float(seam_tolerance))
    for axis, raw_planes in seam_planes.items():
        planes = np.sort(np.asarray(raw_planes, dtype=np.float64))
        if not len(planes):
            continue
        coords = vertices[:, axis]
        ids = np.searchsorted(planes, coords)
        high = planes[np.minimum(ids, len(planes) - 1)]
        low = planes[np.maximum(ids - 1, 0)]
        locked |= (np.abs(coords - high) <= tol) | (np.abs(coords - low) <= tol)
    return locked


@njit(cache=True)
def _point_triangle_distance(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz):
    """Exact Euclidean distance from point P to triangle ABC (Ericson algorithm)."""
    abx, aby, abz = bx - ax, by - ay, bz - az
    acx, acy, acz = cx - ax, cy - ay, cz - az
    apx, apy, apz = px - ax, py - ay, pz - az

    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return np.sqrt(apx * apx + apy * apy + apz * apz)

    bpx, bpy, bpz = px - bx, py - by, pz - bz
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        return np.sqrt(bpx * bpx + bpy * bpy + bpz * bpz)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        dx = apx - v * abx
        dy = apy - v * aby
        dz = apz - v * abz
        return np.sqrt(dx * dx + dy * dy + dz * dz)

    cpx, cpy, cpz = px - cx, py - cy, pz - cz
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        return np.sqrt(cpx * cpx + cpy * cpy + cpz * cpz)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        dx = apx - w * acx
        dy = apy - w * acy
        dz = apz - w * acz
        return np.sqrt(dx * dx + dy * dy + dz * dz)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        dx = bpx - w * (cx - bx)
        dy = bpy - w * (cy - by)
        dz = bpz - w * (cz - bz)
        return np.sqrt(dx * dx + dy * dy + dz * dz)

    denom = va + vb + vc
    if denom <= 1e-30:
        return np.sqrt(apx * apx + apy * apy + apz * apz)
    inv_denom = 1.0 / denom
    v = vb * inv_denom
    w = vc * inv_denom
    dx = apx - abx * v - acx * w
    dy = apy - aby * v - acy * w
    dz = apz - abz * v - acz * w
    return np.sqrt(dx * dx + dy * dy + dz * dz)


@njit(cache=True)
def _min_dist_to_old_ring(px, py, pz, faces, head, links, positions, vertex, other):
    best = 1e300
    slot = head[vertex]
    while slot >= 0:
        i, j = divmod(slot, 3)
        slot = links[slot]
        a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
        if a == b or a == vertex or b == vertex:
            continue
        d = _point_triangle_distance(
            px,
            py,
            pz,
            positions[vertex, 0],
            positions[vertex, 1],
            positions[vertex, 2],
            positions[a, 0],
            positions[a, 1],
            positions[a, 2],
            positions[b, 0],
            positions[b, 1],
            positions[b, 2],
        )
        if d < best:
            best = d
    slot = head[other]
    while slot >= 0:
        i, j = divmod(slot, 3)
        slot = links[slot]
        a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
        if a == b or a == other or b == other or a == vertex or b == vertex:
            continue
        d = _point_triangle_distance(
            px,
            py,
            pz,
            positions[other, 0],
            positions[other, 1],
            positions[other, 2],
            positions[a, 0],
            positions[a, 1],
            positions[a, 2],
            positions[b, 0],
            positions[b, 1],
            positions[b, 2],
        )
        if d < best:
            best = d
    return best


@njit(cache=True)
def _min_dist_to_new_ring(px, py, pz, faces, head, links, positions, keep, drop, cx, cy, cz):
    best = 1e300
    for pass_idx in range(2):
        vertex = keep if pass_idx == 0 else drop
        other = drop if pass_idx == 0 else keep
        slot = head[vertex]
        while slot >= 0:
            i, j = divmod(slot, 3)
            slot = links[slot]
            a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
            if a == b or a == vertex or b == vertex or a == other or b == other:
                continue
            d = _point_triangle_distance(
                px,
                py,
                pz,
                cx,
                cy,
                cz,
                positions[a, 0],
                positions[a, 1],
                positions[a, 2],
                positions[b, 0],
                positions[b, 1],
                positions[b, 2],
            )
            if d < best:
                best = d
    return best


@njit(cache=True)
def _checks_normal_deviation(
    faces, head, links, positions, orig_normals, vertex, other, cx, cy, cz, cos_max_dev
):
    slot = head[vertex]
    while slot >= 0:
        i, j = divmod(slot, 3)
        slot = links[slot]
        a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
        if a == b or a == vertex or b == vertex or a == other or b == other:
            continue
        ux = positions[a, 0] - cx
        uy = positions[a, 1] - cy
        uz = positions[a, 2] - cz
        vx = positions[b, 0] - cx
        vy = positions[b, 1] - cy
        vz = positions[b, 2] - cz
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
        if nlen <= 1e-18:
            return False
        dot = (nx * orig_normals[i, 0] + ny * orig_normals[i, 1] + nz * orig_normals[i, 2]) / nlen
        if dot < cos_max_dev:
            return False
    return True


@njit(cache=True)
def _evaluate_candidate(
    faces,
    head,
    links,
    positions,
    orig_positions,
    orig_normals,
    keep,
    drop,
    cx,
    cy,
    cz,
    bound_k,
    bound_d,
    merged_head,
    merged_next,
    merged_count,
    budget,
    cos_max_dev,
):
    """Evaluate a collapse candidate; return (ok, new_bound, step_err)."""
    pt = np.empty(3, dtype=np.float64)
    pt[0] = cx
    pt[1] = cy
    pt[2] = cz
    if not _preserves_surface(faces, head, links, positions, keep, drop, pt):
        return False, 1e300, 1e300
    if not _preserves_surface(faces, head, links, positions, drop, keep, pt):
        return False, 1e300, 1e300
    if not _checks_normal_deviation(
        faces, head, links, positions, orig_normals, keep, drop, cx, cy, cz, cos_max_dev
    ):
        return False, 1e300, 1e300
    if not _checks_normal_deviation(
        faces, head, links, positions, orig_normals, drop, keep, cx, cy, cz, cos_max_dev
    ):
        return False, 1e300, 1e300

    fwd = _min_dist_to_old_ring(cx, cy, cz, faces, head, links, positions, keep, drop)
    if fwd > budget:
        return False, fwd, fwd

    step_k = _min_dist_to_new_ring(
        positions[keep, 0],
        positions[keep, 1],
        positions[keep, 2],
        faces,
        head,
        links,
        positions,
        keep,
        drop,
        cx,
        cy,
        cz,
    )
    step_d = _min_dist_to_new_ring(
        positions[drop, 0],
        positions[drop, 1],
        positions[drop, 2],
        faces,
        head,
        links,
        positions,
        keep,
        drop,
        cx,
        cy,
        cz,
    )
    if step_k >= 1e299 or step_d >= 1e299:
        return False, 1e300, 1e300

    # Check chord deviation of new surviving 1-ring triangle centroids and edge midpoints
    # against the current 1-ring so long edges spanning curved bumps are caught before rollback.
    chord_err = 0.0
    for pass_idx in range(2):
        vertex = keep if pass_idx == 0 else drop
        other = drop if pass_idx == 0 else keep
        slot = head[vertex]
        while slot >= 0:
            i, j = divmod(slot, 3)
            slot = links[slot]
            a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
            if a == b or a == vertex or b == vertex or a == other or b == other:
                continue
            tx = (cx + positions[a, 0] + positions[b, 0]) / 3.0
            ty = (cy + positions[a, 1] + positions[b, 1]) / 3.0
            tz = (cz + positions[a, 2] + positions[b, 2]) / 3.0
            d_tri = _min_dist_to_old_ring(tx, ty, tz, faces, head, links, positions, keep, drop)
            if d_tri > chord_err:
                chord_err = d_tri
            if chord_err > budget:
                return False, chord_err, chord_err
            ex = 0.5 * (cx + positions[a, 0])
            ey = 0.5 * (cy + positions[a, 1])
            ez = 0.5 * (cz + positions[a, 2])
            d_e = _min_dist_to_old_ring(ex, ey, ez, faces, head, links, positions, keep, drop)
            if d_e > chord_err:
                chord_err = d_e
            if chord_err > budget:
                return False, chord_err, chord_err

    # Conservative bound propagates previous accumulated deviation + step shift.
    step_max = max(step_k, step_d, fwd, chord_err)
    propagated = max(bound_k + step_max, bound_d + step_max)
    total_merged = merged_count[keep] + merged_count[drop]
    if total_merged <= _MAX_EXACT_MERGED_VERTICES:
        bwd_exact = 0.0
        for pass_idx in range(2):
            cur = merged_head[keep] if pass_idx == 0 else merged_head[drop]
            while cur >= 0:
                d = _min_dist_to_new_ring(
                    orig_positions[cur, 0],
                    orig_positions[cur, 1],
                    orig_positions[cur, 2],
                    faces,
                    head,
                    links,
                    positions,
                    keep,
                    drop,
                    cx,
                    cy,
                    cz,
                )
                if d > bwd_exact:
                    bwd_exact = d
                if bwd_exact > budget:
                    return False, bwd_exact, max(fwd, bwd_exact, chord_err)
                cur = merged_next[cur]
        new_bound = max(fwd, bwd_exact, chord_err, propagated)
    else:
        bwd_exact = max(step_k, step_d)
        new_bound = propagated

    if new_bound > budget:
        return False, new_bound, max(fwd, bwd_exact, chord_err)
    return True, new_bound, max(fwd, bwd_exact, chord_err)


@njit(cache=True)
def _replay_tolerance_numba(
    original_faces,
    orig_positions,
    orig_normals,
    vertex_tol,
    protected,
    collapses,
    order,
    native_points,
    has_native,
    cos_max_dev,
    min_face_count,
):
    """Replay QEM collapses while enforcing local tolerance, link condition, and normal bounds."""
    vcount = len(orig_positions)
    fcount = len(original_faces)
    positions = orig_positions.copy()
    faces = original_faces.copy()
    tol = vertex_tol.copy()
    frozen = protected.copy()
    dirty = np.zeros(vcount, dtype=np.bool_)
    bound = np.zeros(vcount, dtype=np.float64)

    merged_head = np.arange(vcount, dtype=np.int32)
    merged_tail = np.arange(vcount, dtype=np.int32)
    merged_next = np.full(vcount, -1, dtype=np.int32)
    merged_count = np.ones(vcount, dtype=np.int32)

    last = np.full(vcount, -1, dtype=np.int32)
    for i in range(len(collapses)):
        k = collapses[i, 0]
        if 0 <= k < vcount:
            last[k] = i
    native = np.full(vcount, -1, dtype=np.int32)
    if has_native:
        for i in range(len(order)):
            native[order[i]] = i

    head = np.full(vcount, -1, dtype=np.int32)
    links = np.empty(faces.size, dtype=np.int32)
    for slot in range(faces.size):
        v = faces[slot // 3, slot % 3]
        links[slot] = head[v]
        head[v] = slot

    marks = np.full(vcount, -1, dtype=np.int32)
    face_alive = np.ones(fcount, dtype=np.bool_)
    alive_faces = fcount
    accepted = 0
    rejected_protected = 0
    rejected_topology = 0
    rejected_error = 0

    for stamp in range(len(collapses)):
        if alive_faces <= min_face_count:
            break
        keep = collapses[stamp, 0]
        drop = collapses[stamp, 1]
        if keep == drop or keep < 0 or drop < 0 or keep >= vcount or drop >= vcount:
            continue
        if head[keep] < 0 or head[drop] < 0:
            continue
        if frozen[keep] or frozen[drop]:
            rejected_protected += 1
            continue
        first, second = _neighbors(faces, head, links, keep, drop, marks, stamp * 2)
        if first == -1:
            rejected_topology += 1
            continue
        if not _safe(faces, head, links, keep, drop, marks, stamp * 2 + 1):
            rejected_topology += 1
            continue

        budget = tol[keep] if tol[keep] < tol[drop] else tol[drop]
        if budget <= 0.0:
            rejected_protected += 1
            continue

        best_ok = False
        best_cx = 0.0
        best_cy = 0.0
        best_cz = 0.0
        best_bound = 1e300
        best_step = 1e300

        # Try native final QEM position first when clean, then fallback candidates.
        if (
            has_native
            and last[keep] == stamp
            and native[keep] >= 0
            and not dirty[keep]
            and not dirty[drop]
        ):
            nx = native_points[native[keep], 0]
            ny = native_points[native[keep], 1]
            nz = native_points[native[keep], 2]
            ok, nb, se = _evaluate_candidate(
                faces,
                head,
                links,
                positions,
                orig_positions,
                orig_normals,
                keep,
                drop,
                nx,
                ny,
                nz,
                bound[keep],
                bound[drop],
                merged_head,
                merged_next,
                merged_count,
                budget,
                cos_max_dev,
            )
            if ok:
                best_ok = True
                best_cx, best_cy, best_cz = nx, ny, nz
                best_bound = nb
                best_step = se

        if not best_ok:
            # Evaluate keep, drop, and midpoint positions.
            mx = 0.5 * (positions[keep, 0] + positions[drop, 0])
            my = 0.5 * (positions[keep, 1] + positions[drop, 1])
            mz = 0.5 * (positions[keep, 2] + positions[drop, 2])
            for ci in range(3):
                if ci == 0:
                    cx, cy, cz = positions[keep, 0], positions[keep, 1], positions[keep, 2]
                elif ci == 1:
                    cx, cy, cz = positions[drop, 0], positions[drop, 1], positions[drop, 2]
                else:
                    cx, cy, cz = mx, my, mz
                ok, nb, se = _evaluate_candidate(
                    faces,
                    head,
                    links,
                    positions,
                    orig_positions,
                    orig_normals,
                    keep,
                    drop,
                    cx,
                    cy,
                    cz,
                    bound[keep],
                    bound[drop],
                    merged_head,
                    merged_next,
                    merged_count,
                    budget,
                    cos_max_dev,
                )
                if ok and (not best_ok or se < best_step or (se == best_step and nb < best_bound)):
                    best_ok = True
                    best_cx, best_cy, best_cz = cx, cy, cz
                    best_bound = nb
                    best_step = se

        if not best_ok:
            dirty[keep] = True
            dirty[drop] = True
            rejected_error += 1
            continue

        # Commit collapse.
        positions[keep, 0] = best_cx
        positions[keep, 1] = best_cy
        positions[keep, 2] = best_cz
        tol[keep] = budget
        bound[keep] = best_bound

        # Splice merged original-vertex lists.
        merged_next[merged_tail[keep]] = merged_head[drop]
        merged_tail[keep] = merged_tail[drop]
        merged_count[keep] += merged_count[drop]

        # Count removed faces once (ignore already-collapsed degenerate faces).
        slot = head[drop]
        while slot >= 0:
            following = links[slot]
            i, j = divmod(slot, 3)
            a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
            if face_alive[i] and (a == keep or b == keep):
                face_alive[i] = False
                alive_faces -= 1
            faces[i, j] = keep
            links[slot] = head[keep]
            head[keep] = slot
            slot = following
        head[drop] = -1
        accepted += 1

    # Compact surviving faces while keeping original face IDs for per-class error reporting.
    used = np.zeros(vcount, dtype=np.bool_)
    surviving_count = 0
    for i in range(fcount):
        a, b, c = faces[i, 0], faces[i, 1], faces[i, 2]
        if a != b and b != c and c != a:
            used[a] = True
            used[b] = True
            used[c] = True
            surviving_count += 1

    comp_order = _used_indices(used, np.int32)
    remap = np.full(vcount, -1, dtype=np.int32)
    for i in range(len(comp_order)):
        remap[comp_order[i]] = i

    out_faces = np.empty((surviving_count, 3), dtype=np.int32)
    surv_orig_ids = np.empty(surviving_count, dtype=np.int32)
    out_idx = 0
    for i in range(fcount):
        a, b, c = faces[i, 0], faces[i, 1], faces[i, 2]
        if a != b and b != c and c != a:
            out_faces[out_idx, 0] = remap[a]
            out_faces[out_idx, 1] = remap[b]
            out_faces[out_idx, 2] = remap[c]
            surv_orig_ids[out_idx] = i
            out_idx += 1

    out_vertices = positions[comp_order]
    max_bound = 0.0
    for i in range(len(comp_order)):
        bval = bound[comp_order[i]]
        if bval > max_bound:
            max_bound = bval

    return (
        out_vertices,
        out_faces,
        surv_orig_ids,
        comp_order,
        bound[comp_order],
        max_bound,
        accepted,
        rejected_protected,
        rejected_topology,
        rejected_error,
    )


def _distance_stats(values: np.ndarray, scale: float) -> dict[str, float]:
    if not len(values):
        return {"mae": 0.0, "rmse": 0.0, "p95": 0.0, "max": 0.0}
    scaled = values * scale
    return {
        "mae": float(np.mean(scaled)),
        "rmse": float(np.sqrt(np.mean(scaled * scaled))),
        "p95": float(np.percentile(scaled, 95)),
        "max": float(np.max(scaled)),
    }


def compute_bidirectional_surface_distances(
    vertices_a: np.ndarray,
    faces_a: np.ndarray,
    vertices_b: np.ndarray,
    faces_b: np.ndarray,
    *,
    sample_count: int = 20_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (d_ab, face_ids_a, d_ba, face_ids_b) using Open3D RaycastingScene."""
    import open3d as o3d

    if len(faces_a) == 0 or len(faces_b) == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return empty_f, empty_i, empty_f, empty_i

    origin = np.mean(vertices_a, axis=0)
    va = np.ascontiguousarray(vertices_a - origin, dtype=np.float32)
    vb = np.ascontiguousarray(vertices_b - origin, dtype=np.float32)

    mesh_a = trimesh.Trimesh(vertices=va, faces=faces_a, process=False)
    mesh_b = trimesh.Trimesh(vertices=vb, faces=faces_b, process=False)
    n = max(1, int(sample_count))
    samples_a, fids_a = trimesh.sample.sample_surface(mesh_a, n, seed=seed)
    samples_b, fids_b = trimesh.sample.sample_surface(mesh_b, n, seed=seed + 1)

    def _build_scene(v: np.ndarray, f: np.ndarray) -> o3d.t.geometry.RaycastingScene:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor(v, dtype=o3d.core.Dtype.Float32),
            o3d.core.Tensor(np.ascontiguousarray(f, dtype=np.uint32), dtype=o3d.core.Dtype.UInt32),
        )
        return scene

    def _query(scene: o3d.t.geometry.RaycastingScene, pts: np.ndarray) -> np.ndarray:
        pts32 = np.ascontiguousarray(pts, dtype=np.float32)
        chunks = []
        for start in range(0, len(pts32), _QUERY_BATCH):
            stop = min(start + _QUERY_BATCH, len(pts32))
            closest = scene.compute_closest_points(
                o3d.core.Tensor(pts32[start:stop], dtype=o3d.core.Dtype.Float32)
            )
            diff = pts32[start:stop] - closest["points"].numpy()
            chunks.append(np.linalg.norm(diff, axis=1).astype(np.float64))
        return np.concatenate(chunks)

    scene_a = _build_scene(va, faces_a)
    scene_b = _build_scene(vb, faces_b)
    d_ab = _query(scene_b, np.asarray(samples_a))
    d_ba = _query(scene_a, np.asarray(samples_b))
    return (
        d_ab,
        np.asarray(fids_a, dtype=np.int64),
        d_ba,
        np.asarray(fids_b, dtype=np.int64),
    )


def _decimate_single_patch(
    vertices: np.ndarray,
    faces: np.ndarray,
    class_ids: np.ndarray,
    vertex_tol: np.ndarray,
    protected: np.ndarray,
    class_tols_units: np.ndarray,
    global_tol_units: float,
    scale_m: float,
    cos_max_dev: float,
    voxel_size: float,
    validation_samples: int,
    check_self_intersections: bool,
    min_face_count: int,
    seed: int,
) -> dict[str, Any]:
    """Run error-limited QEM replay and #266 + bidirectional validation on one patch."""
    import fast_simplification

    n_faces = len(faces)
    n_verts = len(vertices)
    result: dict[str, Any] = {
        "accepted": False,
        "reason": None,
        "vertices": vertices,
        "faces": faces,
        "surv_orig_ids": np.arange(n_faces, dtype=np.int32),
        "comp_order": np.arange(n_verts, dtype=np.int32),
        "conservative_bound_units": 0.0,
        "class_bounds_units": {},
        "d_ab": np.empty(0, dtype=np.float64),
        "c_ab": np.empty(0, dtype=np.int8),
        "d_ba": np.empty(0, dtype=np.float64),
        "c_ba": np.empty(0, dtype=np.int8),
        "collapse_stats": {
            "accepted": 0,
            "rejected_protected": 0,
            "rejected_topology": 0,
            "rejected_error": 0,
        },
    }
    if n_faces < 4 or np.all(protected):
        result["reason"] = "fully_protected"
        return result

    origin = np.mean(vertices, axis=0)
    local_v = np.ascontiguousarray(vertices - origin, dtype=np.float64)
    local_f = np.ascontiguousarray(faces, dtype=np.int32)
    before_boundary, before_keys, before_nm, _ = topology_with_boundary(local_f, n_verts)
    before_boundary_pts = local_v[before_boundary].copy()
    orig_normals, _, _ = _face_normals_and_centers(local_v, local_f)

    target_count = max(4, min(n_faces - 1, max(int(min_face_count), 4)))
    if target_count >= n_faces:
        result["reason"] = "min_face_count_reached"
        return result

    try:
        # Feed meter-scaled coordinates so QEM collapse ordering is scale-invariant.
        native_pts, native_tris, collapses = fast_simplification.simplify(
            local_v * scale_m,
            local_f,
            target_count=target_count,
            preserve_border=True,
            return_collapses=True,
            agg=7,
        )
    except Exception as exc:
        result["reason"] = f"simplifier_error:{type(exc).__name__}"
        return result

    collapses_arr = np.asarray(collapses, dtype=np.int32).reshape(-1, 2)
    if not len(collapses_arr):
        result["reason"] = "no_collapses_proposed"
        return result

    native_pts_arr = np.asarray(native_pts, dtype=np.float64).reshape(-1, 3) / scale_m
    native_tris_arr = np.asarray(native_tris).reshape(-1, 3)
    order = native_roots(local_f, n_verts, native_tris_arr, collapses_arr)
    has_native = order is not None and len(order) == len(native_pts_arr)
    order_arr = np.asarray(order, dtype=np.int32) if has_native else np.empty(0, dtype=np.int32)
    del native_tris, native_tris_arr, collapses

    (
        cand_v,
        cand_f,
        surv_orig_ids,
        comp_order,
        cand_vertex_bounds,
        max_bound,
        n_acc,
        n_rej_prot,
        n_rej_topo,
        n_rej_err,
    ) = _replay_tolerance_numba(
        local_f,
        local_v,
        orig_normals,
        np.ascontiguousarray(vertex_tol, dtype=np.float64),
        np.ascontiguousarray(protected, dtype=np.bool_),
        collapses_arr,
        order_arr,
        native_pts_arr,
        bool(has_native),
        float(cos_max_dev),
        int(max(4, min_face_count)),
    )
    result["collapse_stats"] = {
        "accepted": int(n_acc),
        "rejected_protected": int(n_rej_prot),
        "rejected_topology": int(n_rej_topo),
        "rejected_error": int(n_rej_err),
    }
    if n_acc == 0 or len(cand_f) >= n_faces:
        result["reason"] = "no_valid_collapses"
        return result
    if len(cand_f) < 4:
        result["reason"] = "empty_result"
        return result

    # Boundary preservation check.
    after_boundary, after_keys, after_nm, after_dup = topology_with_boundary(cand_f, len(cand_v))
    if after_dup:
        result["reason"] = "duplicate_faces"
        return result
    if after_nm > before_nm:
        result["reason"] = "non_manifold_edges"
        return result
    if len(after_keys) != len(before_keys) or not np.array_equal(after_keys, before_keys):
        result["reason"] = "boundary_changed"
        return result
    if len(before_boundary):
        after_bpts = cand_v[after_boundary]
        if not np.array_equal(after_bpts, before_boundary_pts):
            dist_b, _ = cKDTree(after_bpts).query(before_boundary_pts)
            if float(dist_b.max()) > 1e-10:
                result["reason"] = "boundary_displaced"
                return result

    # #266 topology validation gate.
    topo_opts = {
        "check_self_intersections": bool(check_self_intersections),
        "check_t_junctions": False,
        "max_reported_locations": 8,
    }
    before_mesh = trimesh.Trimesh(vertices=local_v, faces=local_f, process=False)
    after_mesh = trimesh.Trimesh(vertices=cand_v, faces=cand_f, process=False)
    before_topo = validate_mesh_topology(before_mesh, voxel_size=voxel_size, settings=topo_opts)
    after_topo = validate_mesh_topology(after_mesh, voxel_size=voxel_size, settings=topo_opts)
    checked_keys = ["non_manifold_edges", "duplicate_faces", "degenerate_faces"]
    if check_self_intersections:
        checked_keys.append("self_intersections")
    for key in checked_keys:
        if after_topo["counts"][key] > before_topo["counts"][key]:
            result["reason"] = f"topology_{key}_increased"
            return result

    # Bidirectional surface distance validation.
    n_samples = max(64, min(int(validation_samples), max(64, n_faces * 4)))
    d_ab, fids_a, d_ba, fids_b = compute_bidirectional_surface_distances(
        local_v, local_f, cand_v, cand_f, sample_count=n_samples, seed=seed
    )
    c_ab = class_ids[fids_a]
    cand_classes = class_ids[surv_orig_ids]
    c_ba = cand_classes[fids_b]

    sym = np.concatenate((d_ab, d_ba))
    eps = _FLOAT32_QUANT_EPS
    if float(np.percentile(sym, 95)) > global_tol_units + eps:
        result["reason"] = "global_tolerance_p95_exceeded"
        return result
    if float(np.max(sym)) > global_tol_units * 1.1 + eps:
        result["reason"] = "global_tolerance_max_exceeded"
        return result

    for cid in range(len(CLASS_NAMES_DECIMATION)):
        cls_d = np.concatenate((d_ab[c_ab == cid], d_ba[c_ba == cid]))
        if not len(cls_d):
            continue
        cls_tol = float(class_tols_units[cid])
        if float(np.percentile(cls_d, 95)) > cls_tol + eps:
            result["reason"] = f"class_tolerance_p95_exceeded:{CLASS_NAMES_DECIMATION[cid]}"
            return result
        if float(np.max(cls_d)) > cls_tol * 1.1 + eps:
            result["reason"] = f"class_tolerance_max_exceeded:{CLASS_NAMES_DECIMATION[cid]}"
            return result

    # Per-class conservative error bounds from vertex bounds on surviving faces.
    class_bounds: dict[int, float] = {}
    face_bounds = cand_vertex_bounds[cand_f].max(axis=1)
    for cid in range(len(CLASS_NAMES_DECIMATION)):
        mask = cand_classes == cid
        if np.any(mask):
            class_bounds[cid] = float(np.max(face_bounds[mask]))

    result.update(
        accepted=True,
        reason=None,
        vertices=cand_v + origin,
        faces=cand_f,
        surv_orig_ids=surv_orig_ids,
        comp_order=comp_order,
        conservative_bound_units=float(max_bound),
        class_bounds_units=class_bounds,
        d_ab=d_ab,
        c_ab=c_ab,
        d_ba=d_ba,
        c_ba=c_ba,
    )
    return result


def decimate_mesh_tolerance(
    mesh: trimesh.Trimesh,
    tolerance_settings: dict[str, Any] | None = None,
    *,
    meters_per_unit: float | None = None,
    up_axis: str = "Z",
    voxel_size: float = 0.03,
    preserve_border: bool = True,
    target_face_count: int | None = None,
    semantic_data: dict[str, Any] | None = None,
    protected_face_mask: np.ndarray | None = None,
    seam_planes: dict[int, np.ndarray] | None = None,
    seam_tolerance: float = 1e-6,
    log=log_message,
    metrics: dict[str, Any] | None = None,
) -> trimesh.Trimesh:
    """Simplify a mesh using local semantic-aware geometric error tolerances."""
    started = time.perf_counter()
    scale_m = _validate_meters_per_unit(meters_per_unit)
    cfg = _resolve_settings(tolerance_settings)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_verts = len(vertices)
    n_faces = len(faces)

    if protected_face_mask is not None and len(protected_face_mask) != n_faces:
        raise ValueError("protected_face_mask length must match the mesh face count")

    global_tol_m = float(cfg["global_max_error_m"])
    global_tol_units = global_tol_m / scale_m
    class_tols_m = {
        name: min(float(cfg["class_tolerances_m"][name]), global_tol_m)
        for name in CLASS_NAMES_DECIMATION
    }
    class_tols_units = np.array(
        [class_tols_m[name] / scale_m for name in CLASS_NAMES_DECIMATION], dtype=np.float64
    )
    thin_thickness_m = float(cfg["thin_obstacle_thickness_m"])
    thin_thickness_units = thin_thickness_m / scale_m
    feature_angle = float(cfg["feature_angle_degrees"])
    max_normal_dev = float(cfg["max_normal_deviation_degrees"])
    cos_max_dev = float(np.cos(np.deg2rad(max_normal_dev)))
    patch_target_faces = int(cfg["patch_target_faces"])
    validation_samples = int(cfg["validation_samples_per_patch"])
    check_si = bool(cfg["check_self_intersections"])

    if n_faces < 4:
        if metrics is not None:
            metrics.update(
                mode="tolerance",
                meters_per_unit=scale_m,
                input_faces=n_faces,
                output_faces=n_faces,
                achieved_reduction=0.0,
                retention=1.0,
                kept_input=True,
                semantics_available=False,
                unknown_face_ratio=1.0 if n_faces else 0.0,
                conservative_error_bound_m=0.0,
                measured_surface_error_m={},
                per_class={},
                accepted_patches=0,
                rolled_back_patches=0,
                rollback_reasons={},
                skipped_reasons={"too_few_faces": 1},
                runtime_seconds=time.perf_counter() - started,
            )
        return mesh

    class_ids, class_info = resolve_face_classes(
        vertices,
        faces,
        up_axis=up_axis,
        semantic_data=semantic_data,
        min_confidence=float(cfg["min_confidence"]),
        min_views=int(cfg["min_views"]),
    )

    # Vertex tolerance uses strictest (minimum) incident face tolerance.
    vertex_tol = np.full(n_verts, global_tol_units, dtype=np.float64)
    for start in range(0, n_faces, _FACE_CLASS_BATCH):
        stop = min(start + _FACE_CLASS_BATCH, n_faces)
        tol_b = class_tols_units[class_ids[start:stop]]
        f_b = faces[start:stop]
        for corner in range(3):
            np.minimum.at(vertex_tol, f_b[:, corner], tol_b)

    # Build global protection mask only for corrected faces and seam planes;
    # boundary, feature, semantic-boundary, and thin-obstacle checks run per patch
    # to avoid multi-gigabyte full-mesh edge sorts and raycast BVHs.
    protected = np.zeros(n_verts, dtype=bool)
    protected_face_count = 0
    if protected_face_mask is not None and np.any(protected_face_mask):
        mask = np.asarray(protected_face_mask, dtype=bool)
        protected_face_count = int(np.count_nonzero(mask))
        protected[faces[mask].ravel()] = True

    seam_verts = _seam_locked_vertices(vertices, seam_planes, seam_tolerance)
    protected |= seam_verts

    boundary_verts = np.zeros(n_verts, dtype=bool)
    feature_verts = np.zeros(n_verts, dtype=bool)
    semantic_boundary_verts = np.zeros(n_verts, dtype=bool)
    thin_verts = np.zeros(n_verts, dtype=bool)
    all_protected_verts = protected.copy()
    thin_face_count = 0

    from .mesh_simplification import _trim_free_heap_pages

    # Determine spatial patch count.
    if n_faces <= patch_target_faces:
        part_id = np.zeros(n_faces, dtype=np.uint8)
        shared_mask = np.zeros(n_verts, dtype=bool)
    else:
        desired = max(2, int(np.ceil(n_faces / patch_target_faces)))
        n_parts = 1
        while n_parts < desired and n_parts < 256:
            n_parts *= 2
        if n_parts > 255:
            n_parts = 254
        part_id = _assign_partitions(vertices, faces, min(n_parts, 250))
        shared_mask = _shared_vertices(faces, part_id, n_verts)

    # Pre-group face indices by partition ID once (avoids O(P * F) scans).
    counts = np.bincount(part_id, minlength=int(part_id.max()) + 1)
    unique_parts = np.flatnonzero(counts > 0)
    part_bounds = np.r_[0, np.cumsum(counts)]
    part_order = np.argsort(part_id, kind="stable")
    del part_id
    gc.collect()
    _trim_free_heap_pages()

    log(
        f"[simplification] tolerance mode: faces={n_faces:,}, scale={scale_m} m/unit, "
        f"patches={len(unique_parts)}, semantics={class_info['semantics_available']}, "
        f"unknown={class_info['unknown_face_ratio']:.1%}"
    )

    # Direct O(V) shared-vertex merge: locked shared vertices keep fixed global IDs [0, n_shared).
    use_direct_merge = len(unique_parts) > 1
    if use_direct_merge:
        shared_global_ids = np.flatnonzero(shared_mask)
        n_shared = len(shared_global_ids)
        shared_remap = np.full(n_verts, -1, dtype=np.int64)
        shared_remap[shared_global_ids] = np.arange(n_shared, dtype=np.int64)
        part_vertices_list: list[np.ndarray | None] = [vertices[shared_global_ids]]
        global_vertex_offset = n_shared
        del shared_global_ids
    else:
        shared_remap = np.empty(0, dtype=np.int64)
        part_vertices_list = []
        global_vertex_offset = 0

    part_faces_list: list[np.ndarray | None] = []
    accepted_patches = 0
    rolled_back_patches = 0
    rollback_reasons: Counter[str] = Counter()
    skipped_reasons: Counter[str] = Counter()
    collapse_totals: Counter[str] = Counter()
    overall_bound_units = 0.0
    class_bound_units = np.zeros(len(CLASS_NAMES_DECIMATION), dtype=np.float64)
    all_d_ab: list[np.ndarray] = []
    all_c_ab: list[np.ndarray] = []
    all_d_ba: list[np.ndarray] = []
    all_c_ba: list[np.ndarray] = []
    class_out_counts = np.zeros(len(CLASS_NAMES_DECIMATION), dtype=np.int64)

    # Distribute optional target_face_count floor proportionally across patches.
    global_floor = int(target_face_count) if target_face_count is not None else 0

    for pid in unique_parts:
        f_idx = part_order[part_bounds[pid] : part_bounds[pid + 1]]
        if not len(f_idx):
            continue
        p_faces_global = faces[f_idx]
        p_classes = class_ids[f_idx]
        orig_v_ids, inverse = np.unique(p_faces_global.ravel(), return_inverse=True)
        local_f = inverse.reshape(-1, 3)
        local_v = vertices[orig_v_ids]
        local_vtol = vertex_tol[orig_v_ids]
        local_shared = shared_mask[orig_v_ids]
        local_prot = protected[orig_v_ids] | local_shared

        p_normals, _, p_centers = _face_normals_and_centers(local_v, local_f)
        if preserve_border:
            p_bound, _, _, _ = topology_with_boundary(local_f, len(local_v))
            local_prot |= p_bound
            real_bound = p_bound & ~local_shared if use_direct_merge else p_bound
            if np.any(real_bound):
                boundary_verts[orig_v_ids[real_bound]] = True

        p_feat, p_sem_bound = _detect_feature_and_class_boundary_vertices(
            local_f, p_normals, p_classes, len(local_v), feature_angle
        )
        local_prot |= p_feat | p_sem_bound
        if np.any(p_feat):
            feature_verts[orig_v_ids[p_feat]] = True
        if np.any(p_sem_bound):
            semantic_boundary_verts[orig_v_ids[p_sem_bound]] = True

        if thin_thickness_units > 0.0:
            p_thin_v, p_thin_f = _detect_thin_obstacle_vertices(
                local_v, local_f, p_normals, p_centers, thin_thickness_units
            )
            if p_thin_f:
                local_prot |= p_thin_v
                thin_face_count += p_thin_f
                thin_verts[orig_v_ids[p_thin_v]] = True
            del p_thin_v
        del p_normals, p_centers, p_feat, p_sem_bound

        if np.any(local_prot):
            all_protected_verts[orig_v_ids[local_prot]] = True

        patch_floor = (
            max(4, int(round(global_floor * len(f_idx) / n_faces))) if global_floor > 0 else 4
        )

        outcome = _decimate_single_patch(
            local_v,
            local_f,
            p_classes,
            local_vtol,
            local_prot,
            class_tols_units,
            global_tol_units,
            scale_m,
            cos_max_dev,
            voxel_size,
            validation_samples,
            check_si,
            patch_floor,
            seed=42 + int(pid) * 17,
        )
        for k, v in outcome["collapse_stats"].items():
            collapse_totals[k] += v

        if outcome["accepted"]:
            accepted_patches += 1
            overall_bound_units = max(overall_bound_units, outcome["conservative_bound_units"])
            for cid, bval in outcome["class_bounds_units"].items():
                class_bound_units[cid] = max(class_bound_units[cid], bval)
            all_d_ab.append(outcome["d_ab"])
            all_c_ab.append(outcome["c_ab"])
            all_d_ba.append(outcome["d_ba"])
            all_c_ba.append(outcome["c_ba"])
            surv_classes = p_classes[outcome["surv_orig_ids"]]
            class_out_counts += np.bincount(
                surv_classes.astype(np.int64), minlength=len(CLASS_NAMES_DECIMATION)
            )
            out_v = outcome["vertices"]
            out_f = outcome["faces"].astype(np.int64)
            surv_local = outcome["comp_order"]
        else:
            reason = str(outcome["reason"] or "unknown")
            if reason in {"fully_protected", "min_face_count_reached", "no_collapses_proposed"}:
                skipped_reasons[reason] += 1
            else:
                rolled_back_patches += 1
                rollback_reasons[reason] += 1
            class_out_counts += np.bincount(
                p_classes.astype(np.int64), minlength=len(CLASS_NAMES_DECIMATION)
            )
            out_v = local_v
            out_f = local_f.astype(np.int64)
            surv_local = np.arange(len(local_v), dtype=np.int32)

        if use_direct_merge:
            local_global = orig_v_ids[surv_local]
            mapped_shared = shared_remap[local_global]
            is_priv = mapped_shared < 0
            n_priv = int(np.count_nonzero(is_priv))
            out_map = np.empty(len(surv_local), dtype=np.int64)
            out_map[~is_priv] = mapped_shared[~is_priv]
            out_map[is_priv] = np.arange(
                global_vertex_offset, global_vertex_offset + n_priv, dtype=np.int64
            )
            if n_priv:
                part_vertices_list.append(out_v[is_priv])
                global_vertex_offset += n_priv
            part_faces_list.append(out_map[out_f])
        else:
            part_vertices_list.append(out_v)
            part_faces_list.append(out_f + global_vertex_offset)
            global_vertex_offset += len(out_v)

    del part_order, shared_remap, shared_mask, protected, vertex_tol, class_ids
    gc.collect()
    _trim_free_heap_pages()

    if accepted_patches == 0:
        part_vertices_list.clear()
        part_faces_list.clear()
        result_mesh = mesh
    else:
        total_v = sum(len(a) for a in part_vertices_list if a is not None)
        merged_v = np.empty((total_v, 3), dtype=np.float64)
        cursor_v = 0
        for i in range(len(part_vertices_list)):
            chunk = part_vertices_list[i]
            if chunk is not None:
                merged_v[cursor_v : cursor_v + len(chunk)] = chunk
                cursor_v += len(chunk)
                part_vertices_list[i] = None
        del part_vertices_list

        total_f = sum(len(a) for a in part_faces_list if a is not None)
        merged_f = np.empty((total_f, 3), dtype=np.int64)
        cursor_f = 0
        for i in range(len(part_faces_list)):
            chunk = part_faces_list[i]
            if chunk is not None:
                merged_f[cursor_f : cursor_f + len(chunk)] = chunk
                cursor_f += len(chunk)
                part_faces_list[i] = None
        del part_faces_list
        gc.collect()
        _trim_free_heap_pages()
        result_mesh = trimesh.Trimesh(vertices=merged_v, faces=merged_f, process=False)

    out_faces = len(result_mesh.faces)
    achieved_reduction = 1.0 - (float(out_faces) / n_faces) if n_faces else 0.0

    d_ab_all = np.concatenate(all_d_ab) if all_d_ab else np.empty(0, dtype=np.float64)
    c_ab_all = np.concatenate(all_c_ab) if all_c_ab else np.empty(0, dtype=np.int8)
    d_ba_all = np.concatenate(all_d_ba) if all_d_ba else np.empty(0, dtype=np.float64)
    c_ba_all = np.concatenate(all_c_ba) if all_c_ba else np.empty(0, dtype=np.int8)
    sym_all = np.concatenate((d_ab_all, d_ba_all)) if len(d_ab_all) or len(d_ba_all) else d_ab_all

    measured_surface_error_m = {
        "before_to_after": _distance_stats(d_ab_all, scale_m),
        "after_to_before": _distance_stats(d_ba_all, scale_m),
        "symmetric": _distance_stats(sym_all, scale_m),
        "sample_count_per_direction": int(len(d_ab_all)),
    }

    per_class: dict[str, dict[str, Any]] = {}
    for cid, name in enumerate(CLASS_NAMES_DECIMATION):
        in_c = int(class_info["class_face_counts"][name])
        out_c = int(class_out_counts[cid])
        ab_c = d_ab_all[c_ab_all == cid]
        ba_c = d_ba_all[c_ba_all == cid]
        sym_c = np.concatenate((ab_c, ba_c)) if len(ab_c) or len(ba_c) else ab_c
        per_class[name] = {
            "tolerance_m": float(class_tols_m[name]),
            "input_faces": in_c,
            "output_faces": out_c,
            "reduction": 1.0 - (float(out_c) / in_c) if in_c else 0.0,
            "conservative_error_bound_m": float(class_bound_units[cid] * scale_m),
            "measured_before_to_after_m": _distance_stats(ab_c, scale_m),
            "measured_after_to_before_m": _distance_stats(ba_c, scale_m),
            "measured_symmetric_m": _distance_stats(sym_c, scale_m),
        }

    runtime_seconds = time.perf_counter() - started
    log(
        f"[simplification] tolerance completed: faces {n_faces:,} -> {out_faces:,} "
        f"({achieved_reduction:.1%} reduction), "
        f"patches accepted={accepted_patches} rolled_back={rolled_back_patches}, "
        f"bound={overall_bound_units * scale_m * 1000:.2f} mm, "
        f"sym_p95={measured_surface_error_m['symmetric']['p95'] * 1000:.2f} mm, "
        f"sym_max={measured_surface_error_m['symmetric']['max'] * 1000:.2f} mm "
        f"({runtime_seconds:.2f}s)"
    )

    if metrics is not None:
        metrics.update(
            mode="tolerance",
            meters_per_unit=scale_m,
            global_max_error_m=global_tol_m,
            class_tolerances_m=class_tols_m,
            input_faces=int(n_faces),
            output_faces=int(out_faces),
            achieved_reduction=float(achieved_reduction),
            retention=float(out_faces) / n_faces if n_faces else 1.0,
            kept_input=(accepted_patches == 0),
            semantics_available=bool(class_info["semantics_available"]),
            unknown_face_ratio=float(class_info["unknown_face_ratio"]),
            uncertain_face_count=int(class_info["uncertain_face_count"]),
            ceiling_classification={
                "candidates": class_info["ceiling_candidates"],
                "accepted": class_info["ceiling_accepted"],
                "rejected_as_wall": class_info["ceiling_rejected_as_wall"],
            },
            ramp_faces=int(class_info["ramp_faces"]),
            protection_counts={
                "boundary_vertices": int(np.count_nonzero(boundary_verts)),
                "feature_vertices": int(np.count_nonzero(feature_verts)),
                "semantic_boundary_vertices": int(np.count_nonzero(semantic_boundary_verts)),
                "thin_obstacle_faces": int(thin_face_count),
                "thin_obstacle_vertices": int(np.count_nonzero(thin_verts)),
                "protected_corrected_faces": int(protected_face_count),
                "seam_vertices": int(np.count_nonzero(seam_verts)),
                "total_protected_vertices": int(np.count_nonzero(all_protected_verts)),
            },
            conservative_error_bound_m=float(overall_bound_units * scale_m),
            measured_surface_error_m=measured_surface_error_m,
            per_class=per_class,
            patch_count=int(len(unique_parts)),
            accepted_patches=int(accepted_patches),
            rolled_back_patches=int(rolled_back_patches),
            rollback_reasons=dict(rollback_reasons),
            skipped_reasons=dict(skipped_reasons),
            collapse_stats=dict(collapse_totals),
            runtime_seconds=float(runtime_seconds),
        )
    return result_mesh

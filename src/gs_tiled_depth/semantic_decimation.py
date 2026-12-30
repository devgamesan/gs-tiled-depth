"""Semantic-aware, tolerance-controlled mesh decimation with patch validation."""

from __future__ import annotations

import gc
import os
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import Any

import numpy as np
import trimesh
from numba import njit
from scipy.spatial import cKDTree

from ._partition import _assign_partitions, _shared_vertices
from ._replay import _safe, _used_indices, native_roots
from ._simplification import topology_with_boundary
from ._simplify_worker import SimplifyWorkerPool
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

_MAX_EXACT_MERGED_VERTICES = 128
_FACE_CLASS_BATCH = 500_000
_THIN_RAY_BATCH = 100_000
_QUERY_BATCH = 20_000
_FLOAT32_QUANT_EPS = 1e-6
_COS_COLLINEAR_ANGLE = float(np.cos(np.deg2rad(5.0)))
_COLLINEAR_MAX_DIST_M = 0.0005
_BOUNDARY_POLYLINE_TOL_M = 0.001

_EDGE_KIND_FEATURE = np.uint8(1)
_EDGE_KIND_SEMANTIC = np.uint8(2)
_EDGE_KIND_BOUNDARY = np.uint8(4)

_FAST_SIMPLIFY_LOCK = threading.Lock()
_SIMPLIFY_POOL_BUDGET_BYTES = 768 * 1024 * 1024
_SIMPLIFY_WORKER_BASE_BYTES = 48 * 1024 * 1024
_SIMPLIFY_BYTES_PER_FACE = 450


def _default_patch_workers() -> int:
    """Return bounded worker count for concurrent patch decimation."""
    return min(6, max(1, os.cpu_count() or 1))


def _can_use_simplify_pool() -> bool:
    """Return True when fast_simplification.simplify is unpatched and safe to call in workers."""
    import fast_simplification
    from fast_simplification.simplify import simplify as original_simplify

    return getattr(fast_simplification, "simplify", None) is original_simplify


def _effective_simplify_pool_workers(
    max_patch_faces: int,
    requested_workers: int,
    budget_bytes: int = _SIMPLIFY_POOL_BUDGET_BYTES,
) -> int:
    """Bound subprocess worker count by estimated per-worker RSS; 0 falls back to lock."""
    if requested_workers < 2:
        return 0
    per_worker_bytes = _SIMPLIFY_WORKER_BASE_BYTES + max(0, int(max_patch_faces)) * (
        _SIMPLIFY_BYTES_PER_FACE
    )
    allowed = max(0, int(budget_bytes) // per_worker_bytes)
    capped = min(int(requested_workers), allowed)
    return capped if capped >= 2 else 0


def _propose_collapses(
    local_v: np.ndarray,
    local_f: np.ndarray,
    scale_m: float,
    target_count: int,
    preserve_border: bool,
    simplify_executor: SimplifyWorkerPool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare contiguous arrays and compute fast_simplification collapse proposals."""
    scaled_pts = np.ascontiguousarray(local_v * scale_m, dtype=np.float64)
    tris_i32 = np.ascontiguousarray(local_f, dtype=np.int32)
    if simplify_executor is not None:
        return simplify_executor.simplify(
            scaled_pts,
            tris_i32,
            target_count,
            preserve_border,
            7.0,
        )

    import fast_simplification

    # fast_simplification stores mesh buffers in global C++ namespace Simplify vectors.
    with _FAST_SIMPLIFY_LOCK:
        return fast_simplification.simplify(
            scaled_pts,
            tris_i32,
            target_count=target_count,
            preserve_border=preserve_border,
            return_collapses=True,
            agg=7,
        )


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
        "patch_target_faces": 150_000,
        "validation_samples_per_patch": 4096,
        "check_self_intersections": False,
        "post_plane_flattening": True,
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


def _detect_feature_and_class_boundary_edges(
    faces: np.ndarray,
    face_normals: np.ndarray,
    class_ids: np.ndarray,
    vertex_count: int,
    feature_angle_degrees: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Identify sharp feature edges, semantic class boundary edges, and their vertex masks."""
    n_faces = len(faces)
    feature_verts = np.zeros(vertex_count, dtype=bool)
    semantic_boundary_verts = np.zeros(vertex_count, dtype=bool)
    empty_i32 = np.empty(0, dtype=np.int32)
    if n_faces < 2:
        return empty_i32, empty_i32, empty_i32, empty_i32, feature_verts, semantic_boundary_verts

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
        return empty_i32, empty_i32, empty_i32, empty_i32, feature_verts, semantic_boundary_verts

    u_s = u_arr[order]
    v_s = v_arr[order]
    f_s = f_arr[order]
    f0 = f_s[pair_idx]
    f1 = f_s[pair_idx + 1]
    pu = u_s[pair_idx]
    pv = v_s[pair_idx]

    diff_class = class_ids[f0] != class_ids[f1]
    if np.any(diff_class):
        sem_u = pu[diff_class].astype(np.int32)
        sem_v = pv[diff_class].astype(np.int32)
        semantic_boundary_verts[sem_u] = True
        semantic_boundary_verts[sem_v] = True
    else:
        sem_u = empty_i32
        sem_v = empty_i32

    dots = np.einsum("ij,ij->i", face_normals[f0], face_normals[f1])
    sharp = dots < cos_threshold
    if np.any(sharp):
        feat_u = pu[sharp].astype(np.int32)
        feat_v = pv[sharp].astype(np.int32)
        feature_verts[feat_u] = True
        feature_verts[feat_v] = True
    else:
        feat_u = empty_i32
        feat_v = empty_i32

    return feat_u, feat_v, sem_u, sem_v, feature_verts, semantic_boundary_verts


def _detect_feature_and_class_boundary_vertices(
    faces: np.ndarray,
    face_normals: np.ndarray,
    class_ids: np.ndarray,
    vertex_count: int,
    feature_angle_degrees: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify vertices on sharp feature edges and semantic class boundaries."""
    _, _, _, _, feature_verts, semantic_boundary_verts = _detect_feature_and_class_boundary_edges(
        faces, face_normals, class_ids, vertex_count, feature_angle_degrees
    )
    return feature_verts, semantic_boundary_verts


def _unpack_boundary_edges(
    boundary_mask: np.ndarray, boundary_keys: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Decode sorted rank-indexed boundary edge keys back into local vertex pairs."""
    if not len(boundary_keys):
        empty = np.empty(0, dtype=np.int32)
        return empty, empty
    boundary_ids = np.flatnonzero(boundary_mask).astype(np.int32)
    keys_u64 = boundary_keys.view(np.uint64)
    low_rank = (keys_u64 >> np.uint64(32)).astype(np.int64)
    high_rank = (keys_u64 & np.uint64(0xFFFFFFFF)).astype(np.int64)
    return boundary_ids[low_rank], boundary_ids[high_rank]


@njit(cache=True, nogil=True)
def _build_1d_vertex_constraints_numba(
    n_verts,
    hard_locked_in,
    eu,
    ev,
    ekind,
):
    """Classify vertices into hard-locked, 1D collinear degree-2, or free interior."""
    hard_locked = hard_locked_in.copy()
    collinear_1d = np.zeros(n_verts, dtype=np.bool_)
    col_n0 = np.full(n_verts, -1, dtype=np.int32)
    col_n1 = np.full(n_verts, -1, dtype=np.int32)
    v_kind = np.zeros(n_verts, dtype=np.uint8)
    v_kind_union = np.zeros(n_verts, dtype=np.uint8)
    deg = np.zeros(n_verts, dtype=np.int32)
    kind_mismatch = np.zeros(n_verts, dtype=np.bool_)

    for idx in range(len(eu)):
        u = eu[idx]
        v = ev[idx]
        k = ekind[idx]
        if u == v:
            continue
        v_kind_union[u] |= k
        v_kind_union[v] |= k
        du = deg[u] + 1
        deg[u] = du
        if du == 1:
            col_n0[u] = v
            v_kind[u] = k
        elif du == 2:
            col_n1[u] = v
            if v_kind[u] != k:
                kind_mismatch[u] = True
        else:
            kind_mismatch[u] = True

        dv = deg[v] + 1
        deg[v] = dv
        if dv == 1:
            col_n0[v] = u
            v_kind[v] = k
        elif dv == 2:
            col_n1[v] = u
            if v_kind[v] != k:
                kind_mismatch[v] = True
        else:
            kind_mismatch[v] = True

    for x in range(n_verts):
        if hard_locked[x]:
            continue
        if deg[x] == 2 and not kind_mismatch[x] and col_n0[x] != col_n1[x]:
            collinear_1d[x] = True
        elif deg[x] > 0:
            hard_locked[x] = True

    return hard_locked, collinear_1d, col_n0, col_n1, v_kind, v_kind_union


def _build_1d_constraints(
    n_verts: int,
    hard_locked_in: np.ndarray,
    feat_u: np.ndarray,
    feat_v: np.ndarray,
    sem_u: np.ndarray,
    sem_v: np.ndarray,
    bound_u: np.ndarray,
    bound_v: np.ndarray,
    local_shared: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Merge feature, semantic, and open-boundary edges into per-vertex 1D constraints."""
    hard_in = np.array(hard_locked_in, dtype=bool, copy=True)
    # Lock real-boundary vertices directly adjacent to shared patch vertices so
    # boundary edges touching local_shared stay completely untouched.
    if local_shared is not None and np.any(local_shared) and len(bound_u):
        touches_shared_u = local_shared[bound_u]
        touches_shared_v = local_shared[bound_v]
        if np.any(touches_shared_u):
            hard_in[bound_v[touches_shared_u]] = True
        if np.any(touches_shared_v):
            hard_in[bound_u[touches_shared_v]] = True

    parts_u = []
    parts_v = []
    parts_k = []
    if len(feat_u):
        parts_u.append(feat_u)
        parts_v.append(feat_v)
        parts_k.append(np.full(len(feat_u), _EDGE_KIND_FEATURE, dtype=np.uint8))
    if len(sem_u):
        parts_u.append(sem_u)
        parts_v.append(sem_v)
        parts_k.append(np.full(len(sem_u), _EDGE_KIND_SEMANTIC, dtype=np.uint8))
    if len(bound_u):
        # Exclude pure shared-cut edges (both endpoints shared); they are already hard-locked.
        if local_shared is not None and np.any(local_shared):
            keep_e = ~(local_shared[bound_u] & local_shared[bound_v])
            bu = bound_u[keep_e]
            bv = bound_v[keep_e]
        else:
            bu = bound_u
            bv = bound_v
        if len(bu):
            parts_u.append(bu)
            parts_v.append(bv)
            parts_k.append(np.full(len(bu), _EDGE_KIND_BOUNDARY, dtype=np.uint8))

    if not parts_u:
        return (
            hard_in,
            np.zeros(n_verts, dtype=bool),
            np.full(n_verts, -1, dtype=np.int32),
            np.full(n_verts, -1, dtype=np.int32),
            np.zeros(n_verts, dtype=np.uint8),
            np.zeros(n_verts, dtype=np.uint8),
        )

    all_u = np.concatenate(parts_u).astype(np.int64, copy=False)
    all_v = np.concatenate(parts_v).astype(np.int64, copy=False)
    all_k = np.concatenate(parts_k)
    fwd = all_u < all_v
    eu = np.where(fwd, all_u, all_v)
    ev = np.where(fwd, all_v, all_u)

    keys = (eu.astype(np.uint64) << np.uint64(32)) | ev.astype(np.uint64)
    order = np.argsort(keys, kind="quicksort")
    keys_s = keys[order]
    eu_s = eu[order]
    ev_s = ev[order]
    ek_s = all_k[order]

    # Merge duplicate (u, v) edges across kinds by OR-ing kind bitmasks.
    first = np.empty(len(keys_s), dtype=bool)
    first[0] = True
    first[1:] = keys_s[1:] != keys_s[:-1]
    group_starts = np.flatnonzero(first)
    merged_u = eu_s[group_starts].astype(np.int32)
    merged_v = ev_s[group_starts].astype(np.int32)
    merged_k = np.bitwise_or.reduceat(ek_s, group_starts)

    return _build_1d_vertex_constraints_numba(n_verts, hard_in, merged_u, merged_v, merged_k)


def _detect_thin_obstacle_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    face_centers: np.ndarray,
    thickness_units: float,
    *,
    scene=None,
    origin: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Protect vertices belonging to thin two-sided obstacles via short inward raycasts."""
    vertex_count = len(vertices)
    thin_verts = np.zeros(vertex_count, dtype=bool)
    n_faces = len(faces)
    if thickness_units <= 0.0 or n_faces < 2:
        return thin_verts, 0

    import open3d as o3d

    if scene is None or origin is None:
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


@njit(cache=True, nogil=True)
def _count_degenerate_faces_numba(vertices, faces):
    """Count degenerate faces matching mesh_validation.py's exact criterion."""
    count = 0
    for i in range(len(faces)):
        a = faces[i, 0]
        b = faces[i, 1]
        c = faces[i, 2]
        if a == b or b == c or c == a:
            count += 1
            continue
        ax, ay, az = vertices[a, 0], vertices[a, 1], vertices[a, 2]
        bx, by, bz = vertices[b, 0], vertices[b, 1], vertices[b, 2]
        cx, cy, cz = vertices[c, 0], vertices[c, 1], vertices[c, 2]
        if not (
            np.isfinite(ax)
            and np.isfinite(ay)
            and np.isfinite(az)
            and np.isfinite(bx)
            and np.isfinite(by)
            and np.isfinite(bz)
            and np.isfinite(cx)
            and np.isfinite(cy)
            and np.isfinite(cz)
        ):
            count += 1
            continue
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        area = 0.5 * np.sqrt(nx * nx + ny * ny + nz * nz)
        if not np.isfinite(area) or area <= 1e-12:
            count += 1
    return count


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


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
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
        if d <= 1e-12:
            return 0.0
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
        if d <= 1e-12:
            return 0.0
        if d < best:
            best = d
    return best


@njit(cache=True, nogil=True)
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
            if d <= 1e-12:
                return 0.0
            if d < best:
                best = d
    return best


@njit(cache=True, nogil=True)
def _preserves_surface_xyz(faces, head, links, positions, vertex, other, px, py, pz):
    """Reject inverted surviving triangles without allocating a coordinate array."""
    slot = head[vertex]
    while slot >= 0:
        i, j = divmod(slot, 3)
        slot = links[slot]
        a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
        if a == b or vertex == a or vertex == b:
            continue
        ux = positions[a, 0] - positions[vertex, 0]
        uy = positions[a, 1] - positions[vertex, 1]
        uz = positions[a, 2] - positions[vertex, 2]
        vx = positions[b, 0] - positions[vertex, 0]
        vy = positions[b, 1] - positions[vertex, 1]
        vz = positions[b, 2] - positions[vertex, 2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        dx = px - positions[vertex, 0]
        dy = py - positions[vertex, 1]
        dz = pz - positions[vertex, 2]
        norm2 = nx * nx + ny * ny + nz * nz
        if a != other and b != other and norm2 > 0:
            ux, uy, uz = ux - dx, uy - dy, uz - dz
            vx, vy, vz = vx - dx, vy - dy, vz - dz
            if nx * (uy * vz - uz * vy) + ny * (uz * vx - ux * vz) + nz * (ux * vy - uy * vx) <= 0:
                return False
    return True


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
def _is_collinear_drop(positions, keep, drop, other_n, max_perp_dist, cos_min_angle):
    """Return True if drop lies strictly between keep and other_n along a straight segment."""
    if other_n < 0 or other_n == keep or other_n == drop:
        return False
    abx = positions[other_n, 0] - positions[keep, 0]
    aby = positions[other_n, 1] - positions[keep, 1]
    abz = positions[other_n, 2] - positions[keep, 2]
    ab2 = abx * abx + aby * aby + abz * abz
    if ab2 <= 1e-24:
        return False
    apx = positions[drop, 0] - positions[keep, 0]
    apy = positions[drop, 1] - positions[keep, 1]
    apz = positions[drop, 2] - positions[keep, 2]
    t = (apx * abx + apy * aby + apz * abz) / ab2
    if t <= 0.0 or t >= 1.0:
        return False
    rx = apx - t * abx
    ry = apy - t * aby
    rz = apz - t * abz
    if rx * rx + ry * ry + rz * rz > max_perp_dist * max_perp_dist:
        return False
    pbx = positions[other_n, 0] - positions[drop, 0]
    pby = positions[other_n, 1] - positions[drop, 1]
    pbz = positions[other_n, 2] - positions[drop, 2]
    ap_len = np.sqrt(apx * apx + apy * apy + apz * apz)
    pb_len = np.sqrt(pbx * pbx + pby * pby + pbz * pbz)
    if ap_len <= 1e-12 or pb_len <= 1e-12:
        return False
    cos_ang = (apx * pbx + apy * pby + apz * pbz) / (ap_len * pb_len)
    return cos_ang >= cos_min_angle


@njit(cache=True, nogil=True)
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
    fwd_bound_k,
    fwd_bound_d,
    bwd_bound_k,
    bwd_bound_d,
    max_init_err_merged,
    merged_head,
    merged_next,
    merged_count,
    budget,
    cos_max_dev,
):
    """Evaluate a collapse candidate; return (ok, new_fwd, new_bwd, step_err)."""
    if not _preserves_surface_xyz(faces, head, links, positions, keep, drop, cx, cy, cz):
        return False, 1e300, 1e300, 1e300
    if not _preserves_surface_xyz(faces, head, links, positions, drop, keep, cx, cy, cz):
        return False, 1e300, 1e300, 1e300
    if not _checks_normal_deviation(
        faces, head, links, positions, orig_normals, keep, drop, cx, cy, cz, cos_max_dev
    ):
        return False, 1e300, 1e300, 1e300
    if not _checks_normal_deviation(
        faces, head, links, positions, orig_normals, drop, keep, cx, cy, cz, cos_max_dev
    ):
        return False, 1e300, 1e300, 1e300

    base_fwd = fwd_bound_k if fwd_bound_k >= fwd_bound_d else fwd_bound_d
    rem_fwd = budget - base_fwd
    fwd = _min_dist_to_old_ring(cx, cy, cz, faces, head, links, positions, keep, drop)
    if fwd > rem_fwd:
        return False, base_fwd + fwd, 1e300, fwd

    # Check chord deviation of new surviving 1-ring triangle centroids and edge midpoints
    # against the current 1-ring so long edges spanning curved bumps are caught before rollback.
    chord_err = 0.0
    has_surviving = False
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
            has_surviving = True
            tx = (cx + positions[a, 0] + positions[b, 0]) / 3.0
            ty = (cy + positions[a, 1] + positions[b, 1]) / 3.0
            tz = (cz + positions[a, 2] + positions[b, 2]) / 3.0
            d_tri = _min_dist_to_old_ring(tx, ty, tz, faces, head, links, positions, keep, drop)
            if d_tri > rem_fwd:
                return False, base_fwd + d_tri, 1e300, d_tri
            if d_tri > chord_err:
                chord_err = d_tri
            ex = 0.5 * (cx + positions[a, 0])
            ey = 0.5 * (cy + positions[a, 1])
            ez = 0.5 * (cz + positions[a, 2])
            d_e = _min_dist_to_old_ring(ex, ey, ez, faces, head, links, positions, keep, drop)
            if d_e > rem_fwd:
                return False, base_fwd + d_e, 1e300, d_e
            if d_e > chord_err:
                chord_err = d_e

    if not has_surviving:
        return False, 1e300, 1e300, 1e300

    fwd_step = fwd if fwd >= chord_err else chord_err
    new_fwd = base_fwd + fwd_step
    if new_fwd > budget:
        return False, new_fwd, 1e300, fwd_step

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
                if bwd_exact + max_init_err_merged > budget:
                    return False, new_fwd, bwd_exact + max_init_err_merged, max(fwd_step, bwd_exact)
                cur = merged_next[cur]
        new_bwd = bwd_exact + max_init_err_merged
    else:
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
            return False, 1e300, 1e300, 1e300
        bwd_exact = step_k if step_k >= step_d else step_d
        new_bwd = (bwd_bound_k if bwd_bound_k >= bwd_bound_d else bwd_bound_d) + bwd_exact

    if new_bwd > budget:
        return False, new_fwd, new_bwd, max(fwd_step, bwd_exact)
    return True, new_fwd, new_bwd, max(fwd_step, bwd_exact)


@njit(cache=True, nogil=True)
def _replay_tolerance_numba(
    original_faces,
    orig_positions,
    orig_normals,
    vertex_tol,
    hard_locked_in,
    collinear_1d_in,
    col_n0_in,
    col_n1_in,
    v_kind,
    v_kind_union,
    collapses,
    order,
    native_points,
    has_native,
    cos_max_dev,
    min_face_count,
    collinear_max_dist_units,
    cos_collinear_angle,
    init_fwd_bound,
    init_bwd_bound,
    init_base_err,
):
    """Replay QEM collapses with 1D collinear, one-sided, and tightened error bounds."""
    vcount = len(orig_positions)
    fcount = len(original_faces)
    positions = orig_positions.copy()
    faces = original_faces.copy()
    tol = vertex_tol.copy()
    hard_locked = hard_locked_in.copy()
    collinear_1d = collinear_1d_in.copy()
    col_n0 = col_n0_in.copy()
    col_n1 = col_n1_in.copy()
    dirty = np.zeros(vcount, dtype=np.bool_)
    fwd_bound = init_fwd_bound.copy()
    bwd_bound = init_bwd_bound.copy()
    max_init_err = init_base_err.copy()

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
    accepted_collinear_1d = 0
    accepted_one_sided = 0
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

        # Swap symmetrically when drop is constrained and keep is less constrained,
        # so hard-locked vertices (including local_shared) and 1D curves are never lost.
        swapped = False
        if (hard_locked[drop] or collinear_1d[drop]) and (
            not hard_locked[keep] and not collinear_1d[keep]
        ):
            keep, drop = drop, keep
            swapped = True
        elif hard_locked[drop] and collinear_1d[keep]:
            if (drop == col_n0[keep] or drop == col_n1[keep]) and (
                (v_kind_union[drop] & v_kind[keep]) == v_kind[keep]
            ):
                keep, drop = drop, keep
                swapped = True

        if hard_locked[drop]:
            rejected_protected += 1
            continue

        keep_constrained = hard_locked[keep] or collinear_1d[keep]
        drop_col = collinear_1d[drop]
        mode = 0  # 0: free-free, 1: one-sided interior->constrained, 2: collinear 1D
        col_other = -1

        budget = tol[keep] if tol[keep] < tol[drop] else tol[drop]
        if budget <= 0.0:
            rejected_protected += 1
            continue

        if drop_col:
            # Case 3: 1D collinear collapse along drop's curve onto neighbor keep.
            if keep == col_n0[drop]:
                col_other = col_n1[drop]
            elif keep == col_n1[drop]:
                col_other = col_n0[drop]
            else:
                rejected_protected += 1
                continue
            if (v_kind_union[keep] & v_kind[drop]) != v_kind[drop]:
                rejected_protected += 1
                continue
            # Prevent collapsing a 3-edge 1D loop into a 2-edge loop.
            if collinear_1d[keep] and (col_other == col_n0[keep] or col_other == col_n1[keep]):
                rejected_protected += 1
                continue
            if (
                col_other >= 0
                and collinear_1d[col_other]
                and (col_n0[col_other] == keep or col_n1[col_other] == keep)
            ):
                rejected_protected += 1
                continue
            max_perp = budget * 0.1
            if collinear_max_dist_units < max_perp:
                max_perp = collinear_max_dist_units
            if not _is_collinear_drop(
                positions, keep, drop, col_other, max_perp, cos_collinear_angle
            ):
                rejected_protected += 1
                continue
            mode = 2
        elif keep_constrained:
            # Case 2: one-sided collapse of free interior drop onto constrained keep.
            mode = 1

        if not _safe(faces, head, links, keep, drop, marks, stamp):
            rejected_topology += 1
            continue

        max_init_merged = (
            max_init_err[keep] if max_init_err[keep] >= max_init_err[drop] else max_init_err[drop]
        )

        best_ok = False
        best_cx = 0.0
        best_cy = 0.0
        best_cz = 0.0
        best_fwd = 1e300
        best_bwd = 1e300
        best_step = 1e300

        if mode > 0:
            # Keep stays strictly fixed at its current position.
            cx, cy, cz = positions[keep, 0], positions[keep, 1], positions[keep, 2]
            ok, nf, nb, se = _evaluate_candidate(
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
                fwd_bound[keep],
                fwd_bound[drop],
                bwd_bound[keep],
                bwd_bound[drop],
                max_init_merged,
                merged_head,
                merged_next,
                merged_count,
                budget,
                cos_max_dev,
            )
            if ok:
                best_ok = True
                best_cx, best_cy, best_cz = cx, cy, cz
                best_fwd, best_bwd, best_step = nf, nb, se
        else:
            # Case 1: free-free collapse; try native final QEM position first when clean.
            if (
                not swapped
                and has_native
                and last[keep] == stamp
                and native[keep] >= 0
                and not dirty[keep]
                and not dirty[drop]
            ):
                nx = native_points[native[keep], 0]
                ny = native_points[native[keep], 1]
                nz = native_points[native[keep], 2]
                ok, nf, nb, se = _evaluate_candidate(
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
                    fwd_bound[keep],
                    fwd_bound[drop],
                    bwd_bound[keep],
                    bwd_bound[drop],
                    max_init_merged,
                    merged_head,
                    merged_next,
                    merged_count,
                    budget,
                    cos_max_dev,
                )
                if ok:
                    best_ok = True
                    best_cx, best_cy, best_cz = nx, ny, nz
                    best_fwd, best_bwd, best_step = nf, nb, se

            if not best_ok:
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
                    ok, nf, nb, se = _evaluate_candidate(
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
                        fwd_bound[keep],
                        fwd_bound[drop],
                        bwd_bound[keep],
                        bwd_bound[drop],
                        max_init_merged,
                        merged_head,
                        merged_next,
                        merged_count,
                        budget,
                        cos_max_dev,
                    )
                    best_bound = best_fwd if best_fwd >= best_bwd else best_bwd
                    cur_bound = nf if nf >= nb else nb
                    if ok and (
                        not best_ok
                        or se < best_step
                        or (se == best_step and cur_bound < best_bound)
                    ):
                        best_ok = True
                        best_cx, best_cy, best_cz = cx, cy, cz
                        best_fwd, best_bwd, best_step = nf, nb, se
                        best_bound = cur_bound
                        if best_step <= 0.1 * budget and best_bound <= 0.5 * budget:
                            break

        if not best_ok:
            if mode == 0:
                dirty[keep] = True
            dirty[drop] = True
            rejected_error += 1
            continue

        # Commit collapse.
        positions[keep, 0] = best_cx
        positions[keep, 1] = best_cy
        positions[keep, 2] = best_cz
        tol[keep] = budget
        fwd_bound[keep] = best_fwd
        bwd_bound[keep] = best_bwd
        max_init_err[keep] = max_init_merged

        # Update 1D neighbor links when collapsing a collinear vertex.
        if mode == 2:
            collinear_1d[drop] = False
            if col_other >= 0 and collinear_1d[col_other]:
                if col_n0[col_other] == drop:
                    col_n0[col_other] = keep
                elif col_n1[col_other] == drop:
                    col_n1[col_other] = keep
                if (
                    col_n0[col_other] == col_n1[col_other]
                    or col_n0[col_other] == col_other
                    or col_n1[col_other] == col_other
                ):
                    collinear_1d[col_other] = False
                    hard_locked[col_other] = True
            if collinear_1d[keep]:
                if col_n0[keep] == drop:
                    col_n0[keep] = col_other
                elif col_n1[keep] == drop:
                    col_n1[keep] = col_other
                if col_n0[keep] == col_n1[keep] or col_n0[keep] == keep or col_n1[keep] == keep:
                    collinear_1d[keep] = False
                    hard_locked[keep] = True
            accepted_collinear_1d += 1
        elif mode == 1:
            accepted_one_sided += 1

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
    out_bounds = np.empty(len(comp_order), dtype=np.float64)
    max_bound = 0.0
    for i in range(len(comp_order)):
        vi = comp_order[i]
        bval = fwd_bound[vi] if fwd_bound[vi] >= bwd_bound[vi] else bwd_bound[vi]
        out_bounds[i] = bval
        if bval > max_bound:
            max_bound = bval

    return (
        out_vertices,
        out_faces,
        surv_orig_ids,
        comp_order,
        out_bounds,
        max_init_err[comp_order],
        max_bound,
        accepted,
        accepted_collinear_1d,
        accepted_one_sided,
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


def _build_raycasting_scene(vertices_f32: np.ndarray, faces: np.ndarray):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(
            np.ascontiguousarray(vertices_f32, dtype=np.float32), dtype=o3d.core.Dtype.Float32
        ),
        o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32), dtype=o3d.core.Dtype.UInt32),
    )
    return scene


def _query_closest_distances(scene, points: np.ndarray) -> np.ndarray:
    import open3d as o3d

    pts32 = np.ascontiguousarray(points, dtype=np.float32)
    if not len(pts32):
        return np.empty(0, dtype=np.float64)
    chunks = []
    for start in range(0, len(pts32), _QUERY_BATCH):
        stop = min(start + _QUERY_BATCH, len(pts32))
        closest = scene.compute_closest_points(
            o3d.core.Tensor(pts32[start:stop], dtype=o3d.core.Dtype.Float32)
        )
        diff = pts32[start:stop] - closest["points"].numpy()
        chunks.append(np.linalg.norm(diff, axis=1).astype(np.float64))
    return np.concatenate(chunks)


def compute_bidirectional_surface_distances(
    vertices_a: np.ndarray,
    faces_a: np.ndarray,
    vertices_b: np.ndarray,
    faces_b: np.ndarray,
    *,
    sample_count: int = 20_000,
    seed: int = 42,
    scene_a=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (d_ab, face_ids_a, d_ba, face_ids_b) using Open3D RaycastingScene."""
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

    if scene_a is None:
        scene_a = _build_raycasting_scene(va, faces_a)
    scene_b = _build_raycasting_scene(vb, faces_b)
    d_ab = _query_closest_distances(scene_b, np.asarray(samples_a))
    d_ba = _query_closest_distances(scene_a, np.asarray(samples_b))
    return (
        d_ab,
        np.asarray(fids_a, dtype=np.int64),
        d_ba,
        np.asarray(fids_b, dtype=np.int64),
    )


def _edge_keys_from_pairs(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    if not len(u):
        return np.empty(0, dtype=np.uint64)
    u64 = u.astype(np.uint64)
    v64 = v.astype(np.uint64)
    lo = np.minimum(u64, v64)
    hi = np.maximum(u64, v64)
    keys = (lo << np.uint64(32)) | hi
    keys.sort()
    return keys


def _validate_patch_boundary(
    before_boundary: np.ndarray,
    before_bound_u: np.ndarray,
    before_bound_v: np.ndarray,
    before_keys_len: int,
    before_nm: int,
    before_v: np.ndarray,
    local_shared: np.ndarray,
    after_v: np.ndarray,
    after_f: np.ndarray,
    comp_order: np.ndarray,
    preserve_border: bool,
) -> str | None:
    after_boundary, after_keys, after_nm, after_dup = topology_with_boundary(after_f, len(after_v))
    if after_dup:
        return "duplicate_faces"
    if after_nm > before_nm:
        return "non_manifold_edges"

    has_shared = bool(np.any(local_shared))
    if has_shared:
        # All shared patch vertices must survive at exact original positions.
        shared_in_after = local_shared[comp_order]
        if int(np.count_nonzero(shared_in_after)) != int(np.count_nonzero(local_shared)):
            return "shared_vertex_dropped"
        after_shared_ids = comp_order[shared_in_after]
        if not np.array_equal(after_v[shared_in_after], before_v[after_shared_ids]):
            return "shared_vertex_displaced"

        # Every original boundary edge touching a shared vertex must remain intact.
        touches_shared_before = local_shared[before_bound_u] | local_shared[before_bound_v]
        if np.any(touches_shared_before):
            after_bu, after_bv = _unpack_boundary_edges(after_boundary, after_keys)
            after_bu_orig = comp_order[after_bu]
            after_bv_orig = comp_order[after_bv]
            touches_shared_after = local_shared[after_bu_orig] | local_shared[after_bv_orig]
            req_keys = _edge_keys_from_pairs(
                before_bound_u[touches_shared_before], before_bound_v[touches_shared_before]
            )
            got_keys = _edge_keys_from_pairs(
                after_bu_orig[touches_shared_after], after_bv_orig[touches_shared_after]
            )
            if len(req_keys) != len(got_keys) or not np.array_equal(req_keys, got_keys):
                return "shared_boundary_changed"

    if preserve_border:
        if len(after_keys) > before_keys_len:
            return "boundary_changed"
        if len(before_boundary):
            if not len(after_boundary):
                return "boundary_changed"
            before_bpts = before_v[before_boundary]
            after_bpts = after_v[after_boundary]
            if not np.array_equal(after_bpts, before_bpts):
                dist_b, _ = cKDTree(before_bpts).query(after_bpts)
                if float(dist_b.max()) > 1e-10:
                    return "boundary_displaced"
    return None


def _run_patch_replay_and_validate(
    local_v: np.ndarray,
    local_f: np.ndarray,
    orig_v: np.ndarray,
    orig_f: np.ndarray,
    orig_class_ids: np.ndarray,
    cur_class_ids: np.ndarray,
    vertex_tol: np.ndarray,
    hard_locked_in: np.ndarray,
    local_shared: np.ndarray,
    orig_shared_mask: np.ndarray,
    feature_angle: float,
    preserve_border: bool,
    class_tols_units: np.ndarray,
    global_tol_units: float,
    scale_m: float,
    cos_max_dev: float,
    collinear_max_dist_units: float,
    voxel_size: float,
    validation_samples: int,
    check_self_intersections: bool,
    min_face_count: int,
    seed: int,
    scene_orig,
    before_boundary: np.ndarray,
    before_bound_u: np.ndarray,
    before_bound_v: np.ndarray,
    before_keys_len: int,
    before_nm: int,
    before_topo_counts: dict[str, int],
    init_fwd_bound: np.ndarray,
    init_bwd_bound: np.ndarray,
    init_base_err: np.ndarray,
    has_base_err: bool,
    orig_map_v: np.ndarray | None = None,
    orig_map_f: np.ndarray | None = None,
    *,
    cur_normals: np.ndarray | None = None,
    feat_u: np.ndarray | None = None,
    feat_v: np.ndarray | None = None,
    sem_u: np.ndarray | None = None,
    sem_v: np.ndarray | None = None,
    cur_bound_u: np.ndarray | None = None,
    cur_bound_v: np.ndarray | None = None,
    simplify_executor: SimplifyWorkerPool | None = None,
) -> dict[str, Any]:
    """Run one QEM replay pass and validate against the reference patch."""
    n_faces = len(local_f)
    n_verts = len(local_v)
    out: dict[str, Any] = {
        "accepted": False,
        "reason": None,
        "collapse_stats": {
            "accepted": 0,
            "accepted_collinear_1d": 0,
            "accepted_one_sided": 0,
            "rejected_protected": 0,
            "rejected_topology": 0,
            "rejected_error": 0,
        },
    }
    target_count = max(4, min(n_faces - 1, max(int(min_face_count), 4)))
    if target_count >= n_faces or n_faces < 4:
        out["reason"] = "min_face_count_reached"
        return out

    try:
        native_pts, native_tris, collapses = _propose_collapses(
            local_v,
            local_f,
            scale_m,
            target_count,
            preserve_border,
            simplify_executor=simplify_executor,
        )
    except Exception as exc:
        out["reason"] = f"simplifier_error:{type(exc).__name__}"
        return out

    collapses_arr = np.asarray(collapses, dtype=np.int32).reshape(-1, 2)
    if not len(collapses_arr):
        out["reason"] = "no_collapses_proposed"
        return out

    native_pts_arr = np.asarray(native_pts, dtype=np.float64).reshape(-1, 3) / scale_m
    native_tris_arr = np.asarray(native_tris).reshape(-1, 3)
    order = native_roots(local_f, n_verts, native_tris_arr, collapses_arr)
    has_native = order is not None and len(order) == len(native_pts_arr)
    order_arr = np.asarray(order, dtype=np.int32) if has_native else np.empty(0, dtype=np.int32)
    del native_tris, native_tris_arr, collapses

    if cur_normals is None:
        cur_normals, _, _ = _face_normals_and_centers(local_v, local_f)
    if feat_u is None or feat_v is None or sem_u is None or sem_v is None:
        feat_u, feat_v, sem_u, sem_v, _, _ = _detect_feature_and_class_boundary_edges(
            local_f, cur_normals, cur_class_ids, n_verts, feature_angle
        )
    if preserve_border:
        if cur_bound_u is None or cur_bound_v is None:
            cur_bound_mask, cur_bound_keys, _, _ = topology_with_boundary(local_f, n_verts)
            cur_bu, cur_bv = _unpack_boundary_edges(cur_bound_mask, cur_bound_keys)
        else:
            cur_bu, cur_bv = cur_bound_u, cur_bound_v
    else:
        cur_bu = np.empty(0, dtype=np.int32)
        cur_bv = np.empty(0, dtype=np.int32)

    hard_locked, collinear_1d, col_n0, col_n1, v_kind, v_kind_union = _build_1d_constraints(
        n_verts, hard_locked_in, feat_u, feat_v, sem_u, sem_v, cur_bu, cur_bv, local_shared
    )
    del feat_u, feat_v, sem_u, sem_v, cur_bu, cur_bv

    (
        cand_v,
        cand_f,
        surv_local_ids,
        comp_local,
        cand_vertex_bounds,
        cand_max_init_err,
        max_bound,
        n_acc,
        n_acc_col,
        n_acc_one,
        n_rej_prot,
        n_rej_topo,
        n_rej_err,
    ) = _replay_tolerance_numba(
        local_f,
        local_v,
        cur_normals,
        np.ascontiguousarray(vertex_tol, dtype=np.float64),
        np.ascontiguousarray(hard_locked, dtype=np.bool_),
        np.ascontiguousarray(collinear_1d, dtype=np.bool_),
        col_n0,
        col_n1,
        v_kind,
        v_kind_union,
        collapses_arr,
        order_arr,
        native_pts_arr,
        bool(has_native),
        float(cos_max_dev),
        int(max(4, min_face_count)),
        float(collinear_max_dist_units),
        float(_COS_COLLINEAR_ANGLE),
        np.ascontiguousarray(init_fwd_bound, dtype=np.float64),
        np.ascontiguousarray(init_bwd_bound, dtype=np.float64),
        np.ascontiguousarray(init_base_err, dtype=np.float64),
    )
    out["collapse_stats"] = {
        "accepted": int(n_acc),
        "accepted_collinear_1d": int(n_acc_col),
        "accepted_one_sided": int(n_acc_one),
        "rejected_protected": int(n_rej_prot),
        "rejected_topology": int(n_rej_topo),
        "rejected_error": int(n_rej_err),
    }
    if n_acc == 0 or len(cand_f) >= n_faces:
        out["reason"] = "no_valid_collapses"
        return out
    if len(cand_f) < 4:
        out["reason"] = "empty_result"
        return out

    comp_orig = comp_local if orig_map_v is None else orig_map_v[comp_local]
    surv_orig_ids = surv_local_ids if orig_map_f is None else orig_map_f[surv_local_ids]

    b_reason = _validate_patch_boundary(
        before_boundary,
        before_bound_u,
        before_bound_v,
        before_keys_len,
        before_nm,
        orig_v,
        orig_shared_mask,
        cand_v,
        cand_f,
        comp_orig,
        preserve_border,
    )
    if b_reason is not None:
        out["reason"] = b_reason
        return out

    if check_self_intersections:
        topo_opts = {
            "check_self_intersections": True,
            "check_t_junctions": False,
            "max_reported_locations": 8,
        }
        after_mesh = trimesh.Trimesh(vertices=cand_v, faces=cand_f, process=False)
        after_topo = validate_mesh_topology(after_mesh, voxel_size=voxel_size, settings=topo_opts)
        for key in (
            "non_manifold_edges",
            "duplicate_faces",
            "degenerate_faces",
            "self_intersections",
        ):
            if after_topo["counts"][key] > before_topo_counts[key]:
                out["reason"] = f"topology_{key}_increased"
                return out
    else:
        # _validate_patch_boundary already verified duplicate_faces == 0 and non_manifold_edges <= before.
        if _count_degenerate_faces_numba(cand_v, cand_f) > before_topo_counts["degenerate_faces"]:
            out["reason"] = "topology_degenerate_faces_increased"
            return out

    # Bidirectional surface distance validation against orig_v / orig_f.
    n_samples = max(64, min(int(validation_samples), max(64, len(orig_f) * 4)))
    d_ab, fids_a, d_ba, fids_b = compute_bidirectional_surface_distances(
        orig_v, orig_f, cand_v, cand_f, sample_count=n_samples, seed=seed, scene_a=scene_orig
    )
    c_ab = orig_class_ids[fids_a]
    cand_classes = orig_class_ids[surv_orig_ids]
    c_ba = cand_classes[fids_b]

    if has_base_err:
        orig_face_base = init_base_err[orig_f].max(axis=1)
        cand_face_base = cand_max_init_err[cand_f].max(axis=1)
        d_ab_chk = d_ab + orig_face_base[fids_a]
        d_ba_chk = d_ba + cand_face_base[fids_b]
    else:
        d_ab_chk = d_ab
        d_ba_chk = d_ba

    sym = np.concatenate((d_ab_chk, d_ba_chk))
    eps = _FLOAT32_QUANT_EPS
    sym_p95 = float(np.percentile(sym, 95))
    if sym_p95 > global_tol_units + eps:
        out["reason"] = "global_tolerance_p95_exceeded"
        return out
    if float(np.max(sym)) > global_tol_units * 1.1 + eps:
        out["reason"] = "global_tolerance_max_exceeded"
        return out

    for cid in range(len(CLASS_NAMES_DECIMATION)):
        cls_d = np.concatenate((d_ab_chk[c_ab == cid], d_ba_chk[c_ba == cid]))
        if not len(cls_d):
            continue
        cls_tol = float(class_tols_units[cid])
        if float(np.percentile(cls_d, 95)) > cls_tol + eps:
            out["reason"] = f"class_tolerance_p95_exceeded:{CLASS_NAMES_DECIMATION[cid]}"
            return out
        if float(np.max(cls_d)) > cls_tol * 1.1 + eps:
            out["reason"] = f"class_tolerance_max_exceeded:{CLASS_NAMES_DECIMATION[cid]}"
            return out

    class_bounds: dict[int, float] = {}
    face_bounds = cand_vertex_bounds[cand_f].max(axis=1)
    for cid in range(len(CLASS_NAMES_DECIMATION)):
        mask = cand_classes == cid
        if np.any(mask):
            class_bounds[cid] = float(np.max(face_bounds[mask]))

    out.update(
        accepted=True,
        reason=None,
        vertices=cand_v,
        faces=cand_f,
        surv_orig_ids=surv_orig_ids,
        comp_order=comp_orig,
        cand_classes=cand_classes,
        cand_max_init_err=cand_max_init_err,
        sym_p95=sym_p95,
        conservative_bound_units=float(max_bound),
        class_bounds_units=class_bounds,
        d_ab=d_ab_chk,
        c_ab=c_ab,
        d_ba=d_ba_chk,
        c_ba=c_ba,
    )
    return out


def _decimate_single_patch(
    vertices: np.ndarray,
    faces: np.ndarray,
    class_ids: np.ndarray,
    vertex_tol: np.ndarray,
    hard_locked_in: np.ndarray,
    local_shared: np.ndarray,
    preserve_border: bool,
    feature_angle: float,
    class_tols_units: np.ndarray,
    global_tol_units: float,
    scale_m: float,
    cos_max_dev: float,
    voxel_size: float,
    validation_samples: int,
    check_self_intersections: bool,
    min_face_count: int,
    seed: int,
    local_base_err: np.ndarray | None = None,
    enable_intra_pass2: bool = True,
    *,
    precomputed_origin: np.ndarray | None = None,
    precomputed_local_v: np.ndarray | None = None,
    precomputed_normals: np.ndarray | None = None,
    precomputed_feat_u: np.ndarray | None = None,
    precomputed_feat_v: np.ndarray | None = None,
    precomputed_sem_u: np.ndarray | None = None,
    precomputed_sem_v: np.ndarray | None = None,
    precomputed_before_boundary: np.ndarray | None = None,
    precomputed_before_keys: np.ndarray | None = None,
    precomputed_before_nm: int | None = None,
    precomputed_before_dup: int | None = None,
    precomputed_scene_orig=None,
    simplify_executor: SimplifyWorkerPool | None = None,
) -> dict[str, Any]:
    """Run error-limited QEM replay (plus optional intra-patch Pass 2) and validation on one patch."""
    n_faces = len(faces)
    n_verts = len(vertices)
    base_err = (
        np.zeros(n_verts, dtype=np.float64)
        if local_base_err is None
        else np.ascontiguousarray(local_base_err, dtype=np.float64)
    )
    result: dict[str, Any] = {
        "accepted": False,
        "reason": None,
        "vertices": vertices,
        "faces": faces,
        "surv_orig_ids": np.arange(n_faces, dtype=np.int32),
        "comp_order": np.arange(n_verts, dtype=np.int32),
        "vertex_err_units": base_err,
        "conservative_bound_units": 0.0,
        "class_bounds_units": {},
        "d_ab": np.empty(0, dtype=np.float64),
        "c_ab": np.empty(0, dtype=np.int8),
        "d_ba": np.empty(0, dtype=np.float64),
        "c_ba": np.empty(0, dtype=np.int8),
        "intra_pass2_accepted": False,
        "collapse_stats": {
            "accepted": 0,
            "accepted_collinear_1d": 0,
            "accepted_one_sided": 0,
            "rejected_protected": 0,
            "rejected_topology": 0,
            "rejected_error": 0,
        },
    }
    if n_faces < 4 or np.all(hard_locked_in):
        result["reason"] = "fully_protected"
        return result

    if precomputed_origin is None or precomputed_local_v is None:
        origin = np.mean(vertices, axis=0)
        # Work in meter-scaled local coordinates inside each patch for exact unit invariance
        # across mm/cm/m/km input coordinate frames (including RaycastingScene float32 queries).
        local_v = np.ascontiguousarray((vertices - origin) * scale_m, dtype=np.float64)
    else:
        origin = precomputed_origin
        local_v = precomputed_local_v
    local_f = np.ascontiguousarray(faces, dtype=np.int32)
    patch_vtol = vertex_tol * scale_m
    patch_class_tols = class_tols_units * scale_m
    patch_global_tol = global_tol_units * scale_m
    patch_voxel_size = voxel_size * scale_m
    patch_base_err = base_err * scale_m
    if (
        precomputed_before_boundary is None
        or precomputed_before_keys is None
        or precomputed_before_nm is None
        or precomputed_before_dup is None
    ):
        before_boundary, before_keys, before_nm, before_dup = topology_with_boundary(
            local_f, n_verts
        )
    else:
        before_boundary = precomputed_before_boundary
        before_keys = precomputed_before_keys
        before_nm = precomputed_before_nm
        before_dup = precomputed_before_dup
    before_bu, before_bv = _unpack_boundary_edges(before_boundary, before_keys)
    if check_self_intersections:
        topo_opts = {
            "check_self_intersections": True,
            "check_t_junctions": False,
            "max_reported_locations": 8,
        }
        before_mesh = trimesh.Trimesh(vertices=local_v, faces=local_f, process=False)
        before_topo_counts = validate_mesh_topology(
            before_mesh, voxel_size=patch_voxel_size, settings=topo_opts
        )["counts"]
    else:
        before_topo_counts = {
            "non_manifold_edges": int(before_nm),
            "duplicate_faces": int(before_dup),
            "degenerate_faces": int(_count_degenerate_faces_numba(local_v, local_f)),
        }
    if precomputed_scene_orig is None:
        scene_orig = _build_raycasting_scene(local_v.astype(np.float32), local_f)
    else:
        scene_orig = precomputed_scene_orig
    collinear_max_dist_m = _COLLINEAR_MAX_DIST_M
    has_base_err = local_base_err is not None

    pass1 = _run_patch_replay_and_validate(
        local_v=local_v,
        local_f=local_f,
        orig_v=local_v,
        orig_f=local_f,
        orig_class_ids=class_ids,
        cur_class_ids=class_ids,
        vertex_tol=patch_vtol,
        hard_locked_in=hard_locked_in,
        local_shared=local_shared,
        orig_shared_mask=local_shared,
        feature_angle=feature_angle,
        preserve_border=preserve_border,
        class_tols_units=patch_class_tols,
        global_tol_units=patch_global_tol,
        scale_m=1.0,
        cos_max_dev=cos_max_dev,
        collinear_max_dist_units=collinear_max_dist_m,
        voxel_size=patch_voxel_size,
        validation_samples=validation_samples,
        check_self_intersections=check_self_intersections,
        min_face_count=min_face_count,
        seed=seed,
        scene_orig=scene_orig,
        before_boundary=before_boundary,
        before_bound_u=before_bu,
        before_bound_v=before_bv,
        before_keys_len=len(before_keys),
        before_nm=before_nm,
        before_topo_counts=before_topo_counts,
        init_fwd_bound=patch_base_err,
        init_bwd_bound=patch_base_err,
        init_base_err=patch_base_err,
        has_base_err=has_base_err,
        cur_normals=precomputed_normals,
        feat_u=precomputed_feat_u,
        feat_v=precomputed_feat_v,
        sem_u=precomputed_sem_u,
        sem_v=precomputed_sem_v,
        cur_bound_u=before_bu,
        cur_bound_v=before_bv,
        simplify_executor=simplify_executor,
    )
    stats = dict(pass1["collapse_stats"])
    if not pass1["accepted"]:
        result["reason"] = pass1["reason"]
        result["collapse_stats"] = stats
        return result

    chosen = pass1
    intra_pass2_accepted = False

    # Intra-patch Pass 2: reset vertex error bounds to exact measured distances to M0
    # when Pass 1 still has substantial headroom.
    if (
        enable_intra_pass2
        and not has_base_err
        and len(pass1["faces"]) > max(4, min_face_count)
        and len(pass1["faces"]) > 0.15 * n_faces
        and pass1["sym_p95"] < 0.65 * patch_global_tol
    ):
        cand1_v = pass1["vertices"]
        cand1_f = pass1["faces"]
        cand1_comp = pass1["comp_order"]
        cand1_surv = pass1["surv_orig_ids"]
        cand1_classes = pass1["cand_classes"]
        v_err_1 = _query_closest_distances(scene_orig, cand1_v)

        cand1_vtol = np.full(len(cand1_v), patch_global_tol, dtype=np.float64)
        cls_tol_f = patch_class_tols[cand1_classes]
        for corner in range(3):
            np.minimum.at(cand1_vtol, cand1_f[:, corner], cls_tol_f)
        np.minimum(cand1_vtol, patch_vtol[cand1_comp], out=cand1_vtol)

        pass2 = _run_patch_replay_and_validate(
            local_v=cand1_v,
            local_f=cand1_f,
            orig_v=local_v,
            orig_f=local_f,
            orig_class_ids=class_ids,
            cur_class_ids=cand1_classes,
            vertex_tol=cand1_vtol,
            hard_locked_in=hard_locked_in[cand1_comp],
            local_shared=local_shared[cand1_comp],
            orig_shared_mask=local_shared,
            feature_angle=feature_angle,
            preserve_border=preserve_border,
            class_tols_units=patch_class_tols,
            global_tol_units=patch_global_tol,
            scale_m=1.0,
            cos_max_dev=cos_max_dev,
            collinear_max_dist_units=collinear_max_dist_m,
            voxel_size=patch_voxel_size,
            validation_samples=validation_samples,
            check_self_intersections=check_self_intersections,
            min_face_count=min_face_count,
            seed=seed + 1009,
            scene_orig=scene_orig,
            before_boundary=before_boundary,
            before_bound_u=before_bu,
            before_bound_v=before_bv,
            before_keys_len=len(before_keys),
            before_nm=before_nm,
            before_topo_counts=before_topo_counts,
            init_fwd_bound=v_err_1,
            init_bwd_bound=v_err_1,
            init_base_err=v_err_1,
            has_base_err=False,
            orig_map_v=cand1_comp,
            orig_map_f=cand1_surv,
            simplify_executor=simplify_executor,
        )
        for k, v in pass2["collapse_stats"].items():
            stats[k] = stats.get(k, 0) + v
        if pass2["accepted"] and len(pass2["faces"]) < len(cand1_f):
            chosen = pass2
            intra_pass2_accepted = True

    final_v_err_m = _query_closest_distances(scene_orig, chosen["vertices"])
    if has_base_err:
        final_v_err_m = final_v_err_m + chosen["cand_max_init_err"]

    inv_scale = 1.0 / scale_m
    result.update(
        accepted=True,
        reason=None,
        vertices=chosen["vertices"] * inv_scale + origin,
        faces=chosen["faces"],
        surv_orig_ids=chosen["surv_orig_ids"],
        comp_order=chosen["comp_order"],
        vertex_err_units=final_v_err_m * inv_scale,
        conservative_bound_units=chosen["conservative_bound_units"] * inv_scale,
        class_bounds_units={
            cid: val * inv_scale for cid, val in chosen["class_bounds_units"].items()
        },
        d_ab=chosen["d_ab"] * inv_scale,
        c_ab=chosen["c_ab"],
        d_ba=chosen["d_ba"] * inv_scale,
        c_ba=chosen["c_ba"],
        intra_pass2_accepted=intra_pass2_accepted,
        collapse_stats=stats,
    )
    return result


def _run_patch_pass(
    vertices: np.ndarray,
    faces: np.ndarray,
    class_ids: np.ndarray,
    vertex_tol: np.ndarray,
    hard_protected_base: np.ndarray,
    *,
    class_tols_units: np.ndarray,
    global_tol_units: float,
    scale_m: float,
    thin_thickness_units: float,
    feature_angle: float,
    cos_max_dev: float,
    preserve_border: bool,
    patch_target_faces: int,
    validation_samples: int,
    check_si: bool,
    voxel_size: float,
    global_floor: int,
    partition_shift: int,
    base_vertex_err: np.ndarray | None,
    enable_intra_pass2: bool,
    seed_offset: int,
    log=log_message,
    label: str = "pass1",
    max_workers: int | None = None,
    simplify_executor: SimplifyWorkerPool | None = None,
) -> dict[str, Any]:
    """Run one multi-patch tolerance decimation pass with direct O(V) shared-vertex merge."""
    from .mesh_simplification import _trim_free_heap_pages

    n_verts = len(vertices)
    n_faces = len(faces)
    boundary_verts = np.zeros(n_verts, dtype=bool)
    feature_verts = np.zeros(n_verts, dtype=bool)
    semantic_boundary_verts = np.zeros(n_verts, dtype=bool)
    thin_verts = np.zeros(n_verts, dtype=bool)
    all_protected_verts = hard_protected_base.copy()
    thin_face_count = 0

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
        part_id = _assign_partitions(vertices, faces, min(n_parts, 250), shift=partition_shift)
        shared_mask = _shared_vertices(faces, part_id, n_verts)

    counts = np.bincount(part_id, minlength=int(part_id.max()) + 1)
    unique_parts = np.flatnonzero(counts > 0)
    part_bounds = np.r_[0, np.cumsum(counts)]
    part_order = np.argsort(part_id, kind="stable")
    del part_id
    gc.collect()
    _trim_free_heap_pages()

    use_direct_merge = len(unique_parts) > 1
    track_thin = thin_thickness_units > 0.0
    shared_thin: np.ndarray | None = None
    if use_direct_merge:
        shared_global_ids = np.flatnonzero(shared_mask)
        n_shared = len(shared_global_ids)
        shared_remap = np.full(n_verts, -1, dtype=np.int64)
        shared_remap[shared_global_ids] = np.arange(n_shared, dtype=np.int64)
        part_vertices_list: list[np.ndarray | None] = [vertices[shared_global_ids]]
        part_verr_list: list[np.ndarray | None] = [
            np.zeros(n_shared, dtype=np.float64)
            if base_vertex_err is None
            else base_vertex_err[shared_global_ids].copy()
        ]
        if track_thin:
            shared_thin = np.zeros(n_shared, dtype=bool)
            part_thin_list: list[np.ndarray | None] = [shared_thin]
        else:
            part_thin_list = []
        global_vertex_offset = n_shared
        del shared_global_ids
    else:
        shared_remap = np.empty(0, dtype=np.int64)
        part_vertices_list = []
        part_verr_list = []
        part_thin_list = []
        global_vertex_offset = 0

    part_faces_list: list[np.ndarray | None] = []
    part_classes_list: list[np.ndarray | None] = []
    part_surv_global_fids_list: list[np.ndarray | None] = []
    accepted_patches = 0
    intra_pass2_patches = 0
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
    zero_origin = np.zeros(3, dtype=np.float64)
    thin_thickness_m = thin_thickness_units * scale_m

    def _process_patch(
        pid: int,
        _part_order: np.ndarray = part_order,
        _shared_mask: np.ndarray = shared_mask,
    ) -> dict[str, Any] | None:
        f_idx = _part_order[part_bounds[pid] : part_bounds[pid + 1]]
        if not len(f_idx):
            return None
        p_faces_global = faces[f_idx]
        p_classes = class_ids[f_idx]
        orig_v_ids, inverse = np.unique(p_faces_global.ravel(), return_inverse=True)
        local_f = inverse.reshape(-1, 3)
        local_f_i32 = np.ascontiguousarray(local_f, dtype=np.int32)
        local_v = vertices[orig_v_ids]
        local_vtol = vertex_tol[orig_v_ids]
        local_shared = _shared_mask[orig_v_ids]
        local_hard = hard_protected_base[orig_v_ids] | local_shared
        local_base_err = None if base_vertex_err is None else base_vertex_err[orig_v_ids]

        p_normals, _, p_centers = _face_normals_and_centers(local_v, local_f)
        p_bound, p_keys, p_nm, p_dup = topology_with_boundary(local_f_i32, len(local_v))
        p_real_bound = (
            (p_bound & ~local_shared if use_direct_merge else p_bound) if preserve_border else None
        )

        feat_u, feat_v, sem_u, sem_v, p_feat, p_sem_bound = (
            _detect_feature_and_class_boundary_edges(
                local_f_i32, p_normals, p_classes, len(local_v), feature_angle
            )
        )

        need_thin = track_thin and len(local_f_i32) >= 2
        need_decimate = len(local_f_i32) >= 4 and not np.all(local_hard)
        origin = None
        local_v_m = None
        scene_orig = None
        if need_thin or need_decimate:
            origin = np.mean(local_v, axis=0)
            local_v_m = np.ascontiguousarray((local_v - origin) * scale_m, dtype=np.float64)
            scene_orig = _build_raycasting_scene(local_v_m.astype(np.float32), local_f_i32)

        p_thin_v: np.ndarray | None = None
        p_thin_f = 0
        if need_thin and origin is not None and local_v_m is not None and scene_orig is not None:
            p_centers_m = (p_centers - origin) * scale_m
            p_thin_v, p_thin_f = _detect_thin_obstacle_vertices(
                local_v_m,
                local_f_i32,
                p_normals,
                p_centers_m,
                thin_thickness_m,
                scene=scene_orig,
                origin=zero_origin,
            )
            if p_thin_f:
                local_hard |= p_thin_v
            del p_centers_m
        del p_centers

        patch_floor = (
            max(4, int(round(global_floor * len(f_idx) / n_faces))) if global_floor > 0 else 4
        )

        outcome = _decimate_single_patch(
            local_v,
            local_f_i32,
            p_classes,
            local_vtol,
            local_hard,
            local_shared,
            preserve_border,
            feature_angle,
            class_tols_units,
            global_tol_units,
            scale_m,
            cos_max_dev,
            voxel_size,
            validation_samples,
            check_si,
            patch_floor,
            seed=seed_offset + int(pid) * 17,
            local_base_err=local_base_err,
            enable_intra_pass2=enable_intra_pass2,
            precomputed_origin=origin,
            precomputed_local_v=local_v_m,
            precomputed_normals=p_normals,
            precomputed_feat_u=feat_u,
            precomputed_feat_v=feat_v,
            precomputed_sem_u=sem_u,
            precomputed_sem_v=sem_v,
            precomputed_before_boundary=p_bound,
            precomputed_before_keys=p_keys,
            precomputed_before_nm=p_nm,
            precomputed_before_dup=int(p_dup),
            precomputed_scene_orig=scene_orig,
            simplify_executor=active_simplify_executor,
        )
        del scene_orig, local_v_m, p_normals, feat_u, feat_v, sem_u, sem_v, p_bound, p_keys

        if outcome["accepted"]:
            return {
                "accepted": True,
                "outcome": outcome,
                "orig_v_ids": orig_v_ids,
                "f_idx": f_idx,
                "p_classes": p_classes,
                "p_real_bound": p_real_bound,
                "p_feat": p_feat,
                "p_sem_bound": p_sem_bound,
                "p_thin_v": p_thin_v,
                "p_thin_f": p_thin_f,
                "local_hard": local_hard,
            }
        return {
            "accepted": False,
            "reason": outcome["reason"],
            "collapse_stats": outcome["collapse_stats"],
            "out_v": local_v,
            "out_f": local_f.astype(np.int64),
            "out_verr": (
                np.zeros(len(local_v), dtype=np.float64)
                if local_base_err is None
                else local_base_err
            ),
            "orig_v_ids": orig_v_ids,
            "f_idx": f_idx,
            "p_classes": p_classes,
            "p_real_bound": p_real_bound,
            "p_feat": p_feat,
            "p_sem_bound": p_sem_bound,
            "p_thin_v": p_thin_v,
            "p_thin_f": p_thin_f,
            "local_hard": local_hard,
        }

    def _merge_patch_result(
        res: dict[str, Any] | None,
        _shared_remap: np.ndarray = shared_remap,
    ) -> None:
        nonlocal accepted_patches, intra_pass2_patches, rolled_back_patches
        nonlocal overall_bound_units, thin_face_count, global_vertex_offset, class_out_counts
        if res is None:
            return
        orig_v_ids = res["orig_v_ids"]
        f_idx = res["f_idx"]
        p_classes = res["p_classes"]
        p_real_bound = res["p_real_bound"]
        p_feat = res["p_feat"]
        p_sem_bound = res["p_sem_bound"]
        p_thin_v = res["p_thin_v"]
        p_thin_f = res["p_thin_f"]
        local_hard = res["local_hard"]

        if p_real_bound is not None and np.any(p_real_bound):
            boundary_verts[orig_v_ids[p_real_bound]] = True
            all_protected_verts[orig_v_ids[p_real_bound]] = True
        if np.any(p_feat):
            feature_verts[orig_v_ids[p_feat]] = True
            all_protected_verts[orig_v_ids[p_feat]] = True
        if np.any(p_sem_bound):
            semantic_boundary_verts[orig_v_ids[p_sem_bound]] = True
            all_protected_verts[orig_v_ids[p_sem_bound]] = True
        if p_thin_f and p_thin_v is not None:
            thin_face_count += p_thin_f
            thin_verts[orig_v_ids[p_thin_v]] = True
        if np.any(local_hard):
            all_protected_verts[orig_v_ids[local_hard]] = True

        if res["accepted"]:
            outcome = res["outcome"]
            for k, v in outcome["collapse_stats"].items():
                collapse_totals[k] += v
            accepted_patches += 1
            if outcome["intra_pass2_accepted"]:
                intra_pass2_patches += 1
            overall_bound_units = max(overall_bound_units, outcome["conservative_bound_units"])
            for cid, bval in outcome["class_bounds_units"].items():
                class_bound_units[cid] = max(class_bound_units[cid], bval)
            all_d_ab.append(outcome["d_ab"])
            all_c_ab.append(outcome["c_ab"])
            all_d_ba.append(outcome["d_ba"])
            all_c_ba.append(outcome["c_ba"])
            surv_orig_local = outcome["surv_orig_ids"]
            surv_classes = p_classes[surv_orig_local]
            class_out_counts += np.bincount(
                surv_classes.astype(np.int64), minlength=len(CLASS_NAMES_DECIMATION)
            )
            out_v = outcome["vertices"]
            out_f = outcome["faces"].astype(np.int64)
            out_verr = outcome["vertex_err_units"]
            surv_local = outcome["comp_order"]
            part_classes_list.append(surv_classes)
            part_surv_global_fids_list.append(f_idx[surv_orig_local])
        else:
            for k, v in res["collapse_stats"].items():
                collapse_totals[k] += v
            reason = str(res["reason"] or "unknown")
            if reason in {"fully_protected", "min_face_count_reached", "no_collapses_proposed"}:
                skipped_reasons[reason] += 1
            else:
                rolled_back_patches += 1
                rollback_reasons[reason] += 1
            class_out_counts += np.bincount(
                p_classes.astype(np.int64), minlength=len(CLASS_NAMES_DECIMATION)
            )
            out_v = res["out_v"]
            out_f = res["out_f"]
            out_verr = res["out_verr"]
            surv_local = np.arange(len(out_v), dtype=np.int32)
            part_classes_list.append(p_classes)
            part_surv_global_fids_list.append(f_idx)

        if use_direct_merge:
            local_global = orig_v_ids[surv_local]
            mapped_shared = _shared_remap[local_global]
            is_priv = mapped_shared < 0
            n_priv = int(np.count_nonzero(is_priv))
            out_map = np.empty(len(surv_local), dtype=np.int64)
            out_map[~is_priv] = mapped_shared[~is_priv]
            out_map[is_priv] = np.arange(
                global_vertex_offset, global_vertex_offset + n_priv, dtype=np.int64
            )
            if track_thin and p_thin_v is not None and shared_thin is not None:
                surv_thin = p_thin_v[surv_local]
                if np.any(~is_priv):
                    shared_thin[mapped_shared[~is_priv]] |= surv_thin[~is_priv]
                if n_priv:
                    part_thin_list.append(surv_thin[is_priv])
            elif track_thin and n_priv:
                part_thin_list.append(np.zeros(n_priv, dtype=bool))
            if n_priv:
                part_vertices_list.append(out_v[is_priv])
                part_verr_list.append(out_verr[is_priv])
                global_vertex_offset += n_priv
            part_faces_list.append(out_map[out_f])
        else:
            part_vertices_list.append(out_v)
            part_verr_list.append(out_verr)
            if track_thin:
                surv_thin = (
                    p_thin_v[surv_local]
                    if p_thin_v is not None
                    else np.zeros(len(surv_local), dtype=bool)
                )
                part_thin_list.append(surv_thin)
            part_faces_list.append(out_f + global_vertex_offset)
            global_vertex_offset += len(out_v)

    workers = _default_patch_workers() if max_workers is None else max(1, int(max_workers))
    active_simplify_executor: SimplifyWorkerPool | None = simplify_executor
    simplify_pool_workers = 0
    if workers <= 1 or len(unique_parts) <= 1:
        for pid in unique_parts:
            _merge_patch_result(_process_patch(int(pid)))
    else:
        with ExitStack() as stack:
            if active_simplify_executor is None and _can_use_simplify_pool():
                max_patch_faces = int(counts[unique_parts].max())
                pool_workers = _effective_simplify_pool_workers(max_patch_faces, workers)
                if pool_workers >= 2:
                    active_simplify_executor = stack.enter_context(SimplifyWorkerPool(pool_workers))
                    simplify_pool_workers = pool_workers
            elif active_simplify_executor is not None:
                simplify_pool_workers = active_simplify_executor.max_workers

            # Warm up Numba nogil kernels and disk cache on the main thread before fan-out.
            _merge_patch_result(_process_patch(int(unique_parts[0])))
            remaining = [int(pid) for pid in unique_parts[1:]]
            executor = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
            pending = deque()
            next_idx = 0
            while next_idx < len(remaining) and len(pending) < workers:
                pending.append(executor.submit(_process_patch, remaining[next_idx]))
                next_idx += 1
            while pending:
                res = pending.popleft().result()
                if next_idx < len(remaining):
                    pending.append(executor.submit(_process_patch, remaining[next_idx]))
                    next_idx += 1
                _merge_patch_result(res)
                del res

    del _process_patch, _merge_patch_result, part_order, shared_remap, shared_mask
    gc.collect()
    _trim_free_heap_pages()

    log(
        f"[simplification] tolerance {label}: patches={len(unique_parts)} "
        f"accepted={accepted_patches} (intra_pass2={intra_pass2_patches}) "
        f"rolled_back={rolled_back_patches} workers={workers if len(unique_parts) > 1 else 1} "
        f"simplify_pool={simplify_pool_workers}"
    )

    if accepted_patches == 0:
        part_vertices_list.clear()
        part_verr_list.clear()
        part_thin_list.clear()
        part_faces_list.clear()
        part_classes_list.clear()
        part_surv_global_fids_list.clear()
        merged_v = vertices
        merged_f = faces
        merged_verr = (
            np.zeros(n_verts, dtype=np.float64) if base_vertex_err is None else base_vertex_err
        )
        merged_thin_verts = thin_verts
        merged_classes = class_ids
        merged_surv_global_fids = np.arange(n_faces, dtype=np.int64)
    else:
        total_v = sum(len(a) for a in part_vertices_list if a is not None)
        merged_v = np.empty((total_v, 3), dtype=np.float64)
        merged_verr = np.empty(total_v, dtype=np.float64)
        cursor_v = 0
        for i in range(len(part_vertices_list)):
            chunk = part_vertices_list[i]
            echunk = part_verr_list[i]
            if chunk is not None and echunk is not None:
                merged_v[cursor_v : cursor_v + len(chunk)] = chunk
                merged_verr[cursor_v : cursor_v + len(chunk)] = echunk
                cursor_v += len(chunk)
                part_vertices_list[i] = None
                part_verr_list[i] = None
        del part_vertices_list, part_verr_list

        if track_thin:
            merged_thin_verts = np.empty(total_v, dtype=bool)
            cursor_t = 0
            for i in range(len(part_thin_list)):
                tchunk = part_thin_list[i]
                if tchunk is not None:
                    merged_thin_verts[cursor_t : cursor_t + len(tchunk)] = tchunk
                    cursor_t += len(tchunk)
                    part_thin_list[i] = None
            del part_thin_list
        else:
            part_thin_list.clear()
            merged_thin_verts = np.zeros(total_v, dtype=bool)

        total_f = sum(len(a) for a in part_faces_list if a is not None)
        merged_f = np.empty((total_f, 3), dtype=np.int64)
        merged_classes = np.empty(total_f, dtype=np.int8)
        merged_surv_global_fids = np.empty(total_f, dtype=np.int64)
        cursor_f = 0
        for i in range(len(part_faces_list)):
            chunk = part_faces_list[i]
            cchunk = part_classes_list[i]
            schunk = part_surv_global_fids_list[i]
            if chunk is not None and cchunk is not None and schunk is not None:
                merged_f[cursor_f : cursor_f + len(chunk)] = chunk
                merged_classes[cursor_f : cursor_f + len(chunk)] = cchunk
                merged_surv_global_fids[cursor_f : cursor_f + len(chunk)] = schunk
                cursor_f += len(chunk)
                part_faces_list[i] = None
                part_classes_list[i] = None
                part_surv_global_fids_list[i] = None
        del part_faces_list, part_classes_list, part_surv_global_fids_list
        gc.collect()
        _trim_free_heap_pages()

    return {
        "vertices": merged_v,
        "faces": merged_f,
        "vertex_err_units": merged_verr,
        "merged_thin_verts": merged_thin_verts,
        "class_ids": merged_classes,
        "surv_global_fids": merged_surv_global_fids,
        "patch_count": int(len(unique_parts)),
        "accepted_patches": accepted_patches,
        "intra_pass2_patches": intra_pass2_patches,
        "rolled_back_patches": rolled_back_patches,
        "rollback_reasons": rollback_reasons,
        "skipped_reasons": skipped_reasons,
        "collapse_stats": collapse_totals,
        "overall_bound_units": overall_bound_units,
        "class_bound_units": class_bound_units,
        "d_ab": all_d_ab,
        "c_ab": all_c_ab,
        "d_ba": all_d_ba,
        "c_ba": all_c_ba,
        "class_out_counts": class_out_counts,
        "boundary_verts": boundary_verts,
        "feature_verts": feature_verts,
        "semantic_boundary_verts": semantic_boundary_verts,
        "thin_verts": thin_verts,
        "thin_face_count": thin_face_count,
        "all_protected_verts": all_protected_verts,
    }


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

    def _compute_vertex_tol(f_arr: np.ndarray, c_arr: np.ndarray, vcount: int) -> np.ndarray:
        vtol = np.full(vcount, global_tol_units, dtype=np.float64)
        for start in range(0, len(f_arr), _FACE_CLASS_BATCH):
            stop = min(start + _FACE_CLASS_BATCH, len(f_arr))
            tol_b = class_tols_units[c_arr[start:stop]]
            f_b = f_arr[start:stop]
            for corner in range(3):
                np.minimum.at(vtol, f_b[:, corner], tol_b)
        return vtol

    vertex_tol = _compute_vertex_tol(faces, class_ids, n_verts)

    # Build global hard-lock mask only for corrected faces and seam planes;
    # boundary, feature, semantic-boundary, and thin-obstacle checks run per patch.
    hard_protected = np.zeros(n_verts, dtype=bool)
    protected_face_count = 0
    prot_face_mask_bool: np.ndarray | None = None
    if protected_face_mask is not None and np.any(protected_face_mask):
        prot_face_mask_bool = np.asarray(protected_face_mask, dtype=bool)
        protected_face_count = int(np.count_nonzero(prot_face_mask_bool))
        hard_protected[faces[prot_face_mask_bool].ravel()] = True

    seam_verts = _seam_locked_vertices(vertices, seam_planes, seam_tolerance)
    hard_protected |= seam_verts

    global_floor = int(target_face_count) if target_face_count is not None else 0

    log(
        f"[simplification] tolerance mode: faces={n_faces:,}, scale={scale_m} m/unit, "
        f"patch_target={patch_target_faces:,}, semantics={class_info['semantics_available']}, "
        f"unknown={class_info['unknown_face_ratio']:.1%}"
    )

    pass1 = _run_patch_pass(
        vertices,
        faces,
        class_ids,
        vertex_tol,
        hard_protected,
        class_tols_units=class_tols_units,
        global_tol_units=global_tol_units,
        scale_m=scale_m,
        thin_thickness_units=thin_thickness_units,
        feature_angle=feature_angle,
        cos_max_dev=cos_max_dev,
        preserve_border=preserve_border,
        patch_target_faces=patch_target_faces,
        validation_samples=validation_samples,
        check_si=check_si,
        voxel_size=voxel_size,
        global_floor=global_floor,
        partition_shift=0,
        base_vertex_err=None,
        enable_intra_pass2=True,
        seed_offset=42,
        log=log,
        label="pass1",
    )

    del hard_protected, vertex_tol, class_ids

    final_v = pass1["vertices"]
    final_f = pass1["faces"]
    final_classes = pass1["class_ids"]
    final_class_out_counts = pass1["class_out_counts"]
    accepted_patches = pass1["accepted_patches"]
    rolled_back_patches = pass1["rolled_back_patches"]
    rollback_reasons = Counter(pass1["rollback_reasons"])
    skipped_reasons = Counter(pass1["skipped_reasons"])
    collapse_totals = Counter(pass1["collapse_stats"])
    overall_bound_units = pass1["overall_bound_units"]
    class_bound_units = pass1["class_bound_units"].copy()
    all_d_ab = list(pass1["d_ab"])
    all_c_ab = list(pass1["c_ab"])
    all_d_ba = list(pass1["d_ba"])
    all_c_ba = list(pass1["c_ba"])

    pass2_summary: dict[str, Any] | None = None
    if (
        pass1["patch_count"] > 1
        and pass1["accepted_patches"] > 0
        and len(final_f) > max(4, global_floor)
    ):
        p2_verts = final_v
        p2_faces = final_f
        p2_classes = final_classes
        p2_base_err = pass1["vertex_err_units"]
        p2_base_vtol = _compute_vertex_tol(p2_faces, p2_classes, len(p2_verts))
        # _decimate_single_patch already initializes fwd/bwd/base bounds from p2_base_err,
        # so apply only a 5% safety margin here to avoid double-subtracting base error.
        p2_vtol = p2_base_vtol * 0.95
        p2_hard = _seam_locked_vertices(p2_verts, seam_planes, seam_tolerance)
        p2_hard |= pass1["merged_thin_verts"]
        if prot_face_mask_bool is not None:
            p2_prot_faces = prot_face_mask_bool[pass1["surv_global_fids"]]
            if np.any(p2_prot_faces):
                p2_hard[p2_faces[p2_prot_faces].ravel()] = True

        pass2 = _run_patch_pass(
            p2_verts,
            p2_faces,
            p2_classes,
            p2_vtol,
            p2_hard,
            class_tols_units=class_tols_units,
            global_tol_units=global_tol_units,
            scale_m=scale_m,
            thin_thickness_units=0.0,
            feature_angle=feature_angle,
            cos_max_dev=cos_max_dev,
            preserve_border=preserve_border,
            patch_target_faces=patch_target_faces,
            validation_samples=validation_samples,
            check_si=check_si,
            voxel_size=voxel_size,
            global_floor=global_floor,
            partition_shift=1,
            base_vertex_err=p2_base_err,
            enable_intra_pass2=False,
            seed_offset=10_000,
            log=log,
            label="pass2_shifted",
        )
        del p2_vtol, p2_base_vtol, p2_hard

        for k, v in pass2["collapse_stats"].items():
            collapse_totals[k] += v
        pass2_summary = {
            "patch_count": pass2["patch_count"],
            "accepted_patches": pass2["accepted_patches"],
            "rolled_back_patches": pass2["rolled_back_patches"],
            "rollback_reasons": dict(pass2["rollback_reasons"]),
            "skipped_reasons": dict(pass2["skipped_reasons"]),
            "input_faces": int(len(p2_faces)),
            "output_faces": int(len(pass2["faces"])),
        }
        if pass2["accepted_patches"] > 0 and len(pass2["faces"]) < len(final_f):
            final_v = pass2["vertices"]
            final_f = pass2["faces"]
            final_classes = pass2["class_ids"]
            final_class_out_counts = pass2["class_out_counts"]
            accepted_patches += pass2["accepted_patches"]
            rolled_back_patches += pass2["rolled_back_patches"]
            rollback_reasons.update(pass2["rollback_reasons"])
            skipped_reasons.update(pass2["skipped_reasons"])
            overall_bound_units = max(overall_bound_units, pass2["overall_bound_units"])
            np.maximum(class_bound_units, pass2["class_bound_units"], out=class_bound_units)
            all_d_ab.extend(pass2["d_ab"])
            all_c_ab.extend(pass2["c_ab"])
            all_d_ba.extend(pass2["d_ba"])
            all_c_ba.extend(pass2["c_ba"])

    del prot_face_mask_bool
    if accepted_patches == 0:
        result_mesh = mesh
    else:
        result_mesh = trimesh.Trimesh(vertices=final_v, faces=final_f, process=False)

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
        out_c = int(final_class_out_counts[cid])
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
                "boundary_vertices": int(np.count_nonzero(pass1["boundary_verts"])),
                "feature_vertices": int(np.count_nonzero(pass1["feature_verts"])),
                "semantic_boundary_vertices": int(
                    np.count_nonzero(pass1["semantic_boundary_verts"])
                ),
                "thin_obstacle_faces": int(pass1["thin_face_count"]),
                "thin_obstacle_vertices": int(np.count_nonzero(pass1["thin_verts"])),
                "protected_corrected_faces": int(protected_face_count),
                "seam_vertices": int(np.count_nonzero(seam_verts)),
                "total_protected_vertices": int(np.count_nonzero(pass1["all_protected_verts"])),
            },
            conservative_error_bound_m=float(overall_bound_units * scale_m),
            measured_surface_error_m=measured_surface_error_m,
            per_class=per_class,
            patch_count=int(pass1["patch_count"]),
            accepted_patches=int(accepted_patches),
            intra_pass2_patches=int(pass1["intra_pass2_patches"]),
            rolled_back_patches=int(rolled_back_patches),
            rollback_reasons=dict(rollback_reasons),
            skipped_reasons=dict(skipped_reasons),
            collapse_stats=dict(collapse_totals),
            pass1_output_faces=int(len(pass1["faces"])),
            pass2_shifted=pass2_summary,
            runtime_seconds=float(runtime_seconds),
        )
    return result_mesh

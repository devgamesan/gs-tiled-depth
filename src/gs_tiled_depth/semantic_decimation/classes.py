"""Semantic face-class resolution, boundary detection, and 1D vertex constraints."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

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

_FACE_CLASS_BATCH = 500_000
_THIN_RAY_BATCH = 100_000
_EDGE_KIND_FEATURE = np.uint8(1)
_EDGE_KIND_SEMANTIC = np.uint8(2)
_EDGE_KIND_BOUNDARY = np.uint8(4)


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
    from ..semantic_inference import FLOOR_ID, OBSTACLE_ID, STAIRS_ID, WALL_ID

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

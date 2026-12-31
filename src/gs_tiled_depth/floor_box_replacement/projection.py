"""XZ projection and triangle rasterization helpers for floor box replacement."""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.spatial import ConvexHull

from ..mesh_topology import _FACE_BATCH_SIZE


def _face_areas_and_normals_y_up(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute upward projected areas, total areas, and centers in batches."""
    n_faces = len(faces)
    upward_areas = np.empty(n_faces, dtype=np.float32)
    total_areas = np.empty(n_faces, dtype=np.float32)
    centers = np.empty((n_faces, 3), dtype=np.float32)
    for start in range(0, n_faces, _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, n_faces)
        tris = vertices[faces[start:stop]]
        cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        upward_areas[start:stop] = cross[:, 1] * 0.5
        total_areas[start:stop] = np.linalg.norm(cross, axis=1) * 0.5
        centers[start:stop] = tris.mean(axis=1)
    return upward_areas, total_areas, centers


def _minimum_area_yaw(points_xz: np.ndarray) -> float:
    """Return yaw angle (radians) of the minimum-area bounding rectangle in XZ."""
    if len(points_xz) < 3:
        return 0.0
    centered = points_xz - points_xz.mean(axis=0)
    if np.ptp(centered[:, 0]) < 1e-6 or np.ptp(centered[:, 1]) < 1e-6:
        return 0.0
    try:
        hull = ConvexHull(centered)
    except Exception:
        return 0.0
    hull_pts = centered[hull.vertices]
    if len(hull_pts) < 3:
        return 0.0
    edges = np.roll(hull_pts, -1, axis=0) - hull_pts
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    best_area = float("inf")
    best_angle = 0.0
    for edge, length in zip(edges, lengths, strict=True):
        if length <= 1e-12:
            continue
        angle = float(np.arctan2(edge[1], edge[0]))
        c = float(np.cos(angle))
        s = float(np.sin(angle))
        u = hull_pts[:, 0] * c + hull_pts[:, 1] * s
        v = -hull_pts[:, 0] * s + hull_pts[:, 1] * c
        area = float((u.max() - u.min()) * (v.max() - v.min()))
        if area < best_area:
            best_area = area
            best_angle = angle
    return best_angle


def _project_xz(points_xz: np.ndarray, origin_xz: np.ndarray, cos_a: float, sin_a: float):
    d = points_xz - origin_xz
    u = d[..., 0] * cos_a + d[..., 1] * sin_a
    v = -d[..., 0] * sin_a + d[..., 1] * cos_a
    return u, v


def _unproject_xz(
    u: np.ndarray, v: np.ndarray, origin_xz: np.ndarray, cos_a: float, sin_a: float
) -> np.ndarray:
    x = origin_xz[0] + u * cos_a - v * sin_a
    z = origin_xz[1] + u * sin_a + v * cos_a
    return np.column_stack((x, z))


@njit(cache=True)
def _rasterize_overlap_numba(
    u0: np.ndarray,
    u1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    multi: np.ndarray,
    target: np.ndarray,
) -> None:
    for idx in range(len(multi)):
        i = multi[idx]
        for iu in range(u0[i], u1[i] + 1):
            for iv in range(v0[i], v1[i] + 1):
                target[iu, iv] = True


@njit(cache=True)
def _rasterize_barycentric_numba(
    tri_u: np.ndarray,
    tri_v: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    multi: np.ndarray,
    u_min: float,
    v_min: float,
    cell_size: float,
    target: np.ndarray,
) -> None:
    for idx in range(len(multi)):
        i = multi[idx]
        ax = tri_u[i, 0]
        bx = tri_u[i, 1]
        cx = tri_u[i, 2]
        ay = tri_v[i, 0]
        by = tri_v[i, 1]
        cy = tri_v[i, 2]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) <= 1e-18:
            continue
        inv_denom = 1.0 / denom
        c_bc = by - cy
        c_cb = cx - bx
        c_ca = cy - ay
        c_ac = ax - cx
        for iu in range(u0[i], u1[i] + 1):
            pu = u_min + (iu + 0.5) * cell_size - cx
            w1_u = c_bc * pu
            w2_u = c_ca * pu
            for iv in range(v0[i], v1[i] + 1):
                pv = v_min + (iv + 0.5) * cell_size - cy
                w1 = (w1_u + c_cb * pv) * inv_denom
                if w1 < -1e-6:
                    continue
                w2 = (w2_u + c_ac * pv) * inv_denom
                if w2 < -1e-6:
                    continue
                if 1.0 - w1 - w2 >= -1e-6:
                    target[iu, iv] = True


def _rasterize_triangles_uv(
    tri_u: np.ndarray,
    tri_v: np.ndarray,
    u_min: float,
    v_min: float,
    cell_size: float,
    nu: int,
    nv: int,
    target: np.ndarray,
    *,
    mark_all_overlap: bool = False,
) -> None:
    """Rasterize 2D triangles onto a (nu, nv) boolean grid.

    When mark_all_overlap is False, only cells whose center lies inside a
    triangle (or containing a triangle vertex) are marked, avoiding bridging
    small openings. When True, any cell overlapping the triangle AABB is marked
    for conservative obstacle protection.
    """
    if not len(tri_u):
        return
    u0 = np.clip(np.floor((tri_u.min(axis=1) - u_min) / cell_size).astype(np.int64), 0, nu - 1)
    u1 = np.clip(np.floor((tri_u.max(axis=1) - u_min) / cell_size).astype(np.int64), 0, nu - 1)
    v0 = np.clip(np.floor((tri_v.min(axis=1) - v_min) / cell_size).astype(np.int64), 0, nv - 1)
    v1 = np.clip(np.floor((tri_v.max(axis=1) - v_min) / cell_size).astype(np.int64), 0, nv - 1)

    if not mark_all_overlap:
        # Always mark cells containing triangle vertices and centroids first
        # so very thin/small supported triangles still register.
        vu = np.clip(np.floor((tri_u - u_min) / cell_size).astype(np.int64), 0, nu - 1)
        vv = np.clip(np.floor((tri_v - v_min) / cell_size).astype(np.int64), 0, nv - 1)
        target[vu.ravel(), vv.ravel()] = True
        cu = np.clip(np.floor((tri_u.mean(axis=1) - u_min) / cell_size).astype(np.int64), 0, nu - 1)
        cv = np.clip(np.floor((tri_v.mean(axis=1) - v_min) / cell_size).astype(np.int64), 0, nv - 1)
        target[cu, cv] = True

    span_u = u1 - u0
    span_v = v1 - v0
    # Fast path for single-cell triangles
    single = (span_u == 0) & (span_v == 0)
    if np.any(single):
        target[u0[single], v0[single]] = True

    multi = np.flatnonzero(~single)
    if not len(multi):
        return

    if mark_all_overlap:
        _rasterize_overlap_numba(u0, u1, v0, v1, multi, target)
        return

    _rasterize_barycentric_numba(
        np.ascontiguousarray(tri_u, dtype=np.float64),
        np.ascontiguousarray(tri_v, dtype=np.float64),
        u0,
        u1,
        v0,
        v1,
        multi,
        float(u_min),
        float(v_min),
        float(cell_size),
        target,
    )

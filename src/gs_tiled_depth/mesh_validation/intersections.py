"""Spatial-hash self-intersection detection and segment/triangle intersection kernels."""

from __future__ import annotations

import gc
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from numba import njit

from ..mesh_topology import _FACE_BATCH_SIZE
from .manifold import _default_validation_workers

_DEGENERATE_AREA_EPS = 1e-12
_DENSE_RUN_THRESHOLD = 64


@njit(cache=True, nogil=True)
def _cross3(a0: float, a1: float, a2: float, b0: float, b1: float, b2: float):
    return (a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0)


@njit(cache=True, nogil=True)
def _segment_intersects_triangle(
    p0x: float,
    p0y: float,
    p0z: float,
    p1x: float,
    p1y: float,
    p1z: float,
    v0x: float,
    v0y: float,
    v0z: float,
    v1x: float,
    v1y: float,
    v1z: float,
    v2x: float,
    v2y: float,
    v2z: float,
) -> bool:
    """Moller-Trumbore strict interior segment-triangle intersection test."""
    eps = 1e-12
    e1x, e1y, e1z = v1x - v0x, v1y - v0y, v1z - v0z
    e2x, e2y, e2z = v2x - v0x, v2y - v0y, v2z - v0z
    dx, dy, dz = p1x - p0x, p1y - p0y, p1z - p0z
    hx, hy, hz = _cross3(dx, dy, dz, e2x, e2y, e2z)
    det = e1x * hx + e1y * hy + e1z * hz
    if abs(det) < eps:
        return False
    inv_det = 1.0 / det
    sx, sy, sz = p0x - v0x, p0y - v0y, p0z - v0z
    u = (sx * hx + sy * hy + sz * hz) * inv_det
    if u < -1e-9 or u > 1.0 + 1e-9:
        return False
    qx, qy, qz = _cross3(sx, sy, sz, e1x, e1y, e1z)
    v = (dx * qx + dy * qy + dz * qz) * inv_det
    if v < -1e-9 or u + v > 1.0 + 1e-9:
        return False
    t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
    return t > 1e-7 and t < 1.0 - 1e-7


@njit(cache=True, nogil=True)
def _point_in_triangle_2d(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
) -> bool:
    d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by)
    d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy)
    d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay)
    has_neg = (d1 < -1e-11) or (d2 < -1e-11) or (d3 < -1e-11)
    has_pos = (d1 > 1e-11) or (d2 > 1e-11) or (d3 > 1e-11)
    return not (has_neg and has_pos)


@njit(cache=True, nogil=True)
def _segments_intersect_2d(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
) -> bool:
    def orient(px, py, qx, qy, rx, ry):
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    o1 = orient(ax, ay, bx, by, cx, cy)
    o2 = orient(ax, ay, bx, by, dx, dy)
    o3 = orient(cx, cy, dx, dy, ax, ay)
    o4 = orient(cx, cy, dx, dy, bx, by)
    return ((o1 > 1e-11 and o2 < -1e-11) or (o1 < -1e-11 and o2 > 1e-11)) and (
        (o3 > 1e-11 and o4 < -1e-11) or (o3 < -1e-11 and o4 > 1e-11)
    )


@njit(cache=True, nogil=True)
def _triangles_intersect(t1: np.ndarray, t2: np.ndarray) -> bool:
    """Return True if two non-vertex-sharing 3D triangles properly intersect."""
    # Quick AABB reject.
    for axis in range(3):
        min1 = min(t1[0, axis], t1[1, axis], t1[2, axis])
        max1 = max(t1[0, axis], t1[1, axis], t1[2, axis])
        min2 = min(t2[0, axis], t2[1, axis], t2[2, axis])
        max2 = max(t2[0, axis], t2[1, axis], t2[2, axis])
        if max1 < min2 - 1e-12 or max2 < min1 - 1e-12:
            return False

    # Plane of t1 vs vertices of t2.
    n1x, n1y, n1z = _cross3(
        t1[1, 0] - t1[0, 0],
        t1[1, 1] - t1[0, 1],
        t1[1, 2] - t1[0, 2],
        t1[2, 0] - t1[0, 0],
        t1[2, 1] - t1[0, 1],
        t1[2, 2] - t1[0, 2],
    )
    n1_len = (n1x * n1x + n1y * n1y + n1z * n1z) ** 0.5
    if n1_len < 1e-15:
        return False
    d0 = (
        (t2[0, 0] - t1[0, 0]) * n1x + (t2[0, 1] - t1[0, 1]) * n1y + (t2[0, 2] - t1[0, 2]) * n1z
    ) / n1_len
    d1 = (
        (t2[1, 0] - t1[0, 0]) * n1x + (t2[1, 1] - t1[0, 1]) * n1y + (t2[1, 2] - t1[0, 2]) * n1z
    ) / n1_len
    d2 = (
        (t2[2, 0] - t1[0, 0]) * n1x + (t2[2, 1] - t1[0, 1]) * n1y + (t2[2, 2] - t1[0, 2]) * n1z
    ) / n1_len

    tol = 1e-9
    if (d0 > tol and d1 > tol and d2 > tol) or (d0 < -tol and d1 < -tol and d2 < -tol):
        return False

    # Coplanar overlap test.
    if abs(d0) <= tol and abs(d1) <= tol and abs(d2) <= tol:
        ax = abs(n1x)
        ay = abs(n1y)
        az = abs(n1z)
        if ax >= ay and ax >= az:
            c0, c1 = 1, 2
        elif ay >= az:
            c0, c1 = 0, 2
        else:
            c0, c1 = 0, 1
        # Check edge crossings in dominant 2D projection.
        for i in range(3):
            ni = (i + 1) % 3
            for j in range(3):
                nj = (j + 1) % 3
                if _segments_intersect_2d(
                    t1[i, c0],
                    t1[i, c1],
                    t1[ni, c0],
                    t1[ni, c1],
                    t2[j, c0],
                    t2[j, c1],
                    t2[nj, c0],
                    t2[nj, c1],
                ):
                    return True
        # Check centroid containment.
        m1x = (t1[0, c0] + t1[1, c0] + t1[2, c0]) / 3.0
        m1y = (t1[0, c1] + t1[1, c1] + t1[2, c1]) / 3.0
        if _point_in_triangle_2d(
            m1x, m1y, t2[0, c0], t2[0, c1], t2[1, c0], t2[1, c1], t2[2, c0], t2[2, c1]
        ):
            return True
        m2x = (t2[0, c0] + t2[1, c0] + t2[2, c0]) / 3.0
        m2y = (t2[0, c1] + t2[1, c1] + t2[2, c1]) / 3.0
        if _point_in_triangle_2d(
            m2x, m2y, t1[0, c0], t1[0, c1], t1[1, c0], t1[1, c1], t1[2, c0], t1[2, c1]
        ):
            return True
        return False

    # Test edges of t2 against t1 and edges of t1 against t2.
    for i in range(3):
        j = (i + 1) % 3
        if _segment_intersects_triangle(
            t2[i, 0],
            t2[i, 1],
            t2[i, 2],
            t2[j, 0],
            t2[j, 1],
            t2[j, 2],
            t1[0, 0],
            t1[0, 1],
            t1[0, 2],
            t1[1, 0],
            t1[1, 1],
            t1[1, 2],
            t1[2, 0],
            t1[2, 1],
            t1[2, 2],
        ):
            return True
        if _segment_intersects_triangle(
            t1[i, 0],
            t1[i, 1],
            t1[i, 2],
            t1[j, 0],
            t1[j, 1],
            t1[j, 2],
            t2[0, 0],
            t2[0, 1],
            t2[0, 2],
            t2[1, 0],
            t2[1, 1],
            t2[1, 2],
            t2[2, 0],
            t2[2, 1],
            t2[2, 2],
        ):
            return True
    return False


@njit(cache=True, nogil=True)
def _cell_key(cx: int, cy: int, cz: int, use_bitpack: bool) -> np.uint64:
    if use_bitpack:
        return (np.uint64(cx) << np.uint64(42)) | (np.uint64(cy) << np.uint64(21)) | np.uint64(cz)
    return (
        (np.uint64(cx) * np.uint64(73856093))
        ^ (np.uint64(cy) * np.uint64(19349663))
        ^ (np.uint64(cz) * np.uint64(83492791))
    )


@njit(cache=True)
def _pack_cell_entries(
    lo_cells: np.ndarray,
    hi_cells: np.ndarray,
    use_bitpack: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Emit (cell_key, normal_position_index) arrays for all occupied AABB cells."""
    n = len(lo_cells)
    total = 0
    for idx in range(n):
        dx = hi_cells[idx, 0] - lo_cells[idx, 0] + 1
        dy = hi_cells[idx, 1] - lo_cells[idx, 1] + 1
        dz = hi_cells[idx, 2] - lo_cells[idx, 2] + 1
        total += dx * dy * dz

    keys = np.empty(total, dtype=np.uint64)
    normal_pos = np.empty(total, dtype=np.int32)
    out = 0
    for idx in range(n):
        ci = np.int32(idx)
        x0 = lo_cells[idx, 0]
        y0 = lo_cells[idx, 1]
        z0 = lo_cells[idx, 2]
        x1 = hi_cells[idx, 0]
        y1 = hi_cells[idx, 1]
        z1 = hi_cells[idx, 2]
        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                for cz in range(z0, z1 + 1):
                    keys[out] = _cell_key(cx, cy, cz, use_bitpack)
                    normal_pos[out] = ci
                    out += 1
    return keys, normal_pos


@njit(cache=True, nogil=True)
def _load_triangle(vertices: np.ndarray, v0: int, v1: int, v2: int, out: np.ndarray) -> None:
    out[0, 0] = vertices[v0, 0]
    out[0, 1] = vertices[v0, 1]
    out[0, 2] = vertices[v0, 2]
    out[1, 0] = vertices[v1, 0]
    out[1, 1] = vertices[v1, 1]
    out[1, 2] = vertices[v1, 2]
    out[2, 0] = vertices[v2, 0]
    out[2, 1] = vertices[v2, 1]
    out[2, 2] = vertices[v2, 2]


@njit(cache=True, nogil=True)
def _segment_pierces_triangle_interior(
    p00: float,
    p01: float,
    p02: float,
    p10: float,
    p11: float,
    p12: float,
    v00: float,
    v01: float,
    v02: float,
    v10: float,
    v11: float,
    v12: float,
    v20: float,
    v21: float,
    v22: float,
) -> bool:
    """Return True if segment (p0, p1) crosses the strict interior of triangle (v0, v1, v2)."""
    e10 = v10 - v00
    e11 = v11 - v01
    e12 = v12 - v02
    e20 = v20 - v00
    e21 = v21 - v01
    e22 = v22 - v02
    d0 = p10 - p00
    d1 = p11 - p01
    d2 = p12 - p02

    h0 = d1 * e22 - d2 * e21
    h1 = d2 * e20 - d0 * e22
    h2 = d0 * e21 - d1 * e20
    det = e10 * h0 + e11 * h1 + e12 * h2
    if abs(det) <= 1e-12:
        return False
    inv_det = 1.0 / det

    s0 = p00 - v00
    s1 = p01 - v01
    s2 = p02 - v02
    u = inv_det * (s0 * h0 + s1 * h1 + s2 * h2)
    if u <= 1e-9 or u >= 1.0 - 1e-9:
        return False

    q0 = s1 * e12 - s2 * e11
    q1 = s2 * e10 - s0 * e12
    q2 = s0 * e11 - s1 * e10
    v = inv_det * (d0 * q0 + d1 * q1 + d2 * q2)
    if v <= 1e-9 or u + v >= 1.0 - 1e-9:
        return False

    t = inv_det * (e20 * q0 + e21 * q1 + e22 * q2)
    return 1e-9 < t < 1.0 - 1e-9


@njit(cache=True, nogil=True)
def _ray_strictly_inside_wedge_2d(
    p0: float,
    p1: float,
    p_len: float,
    w10: float,
    w11: float,
    w1_len: float,
    w20: float,
    w21: float,
    w2_len: float,
) -> bool:
    d1 = w10 * p1 - w11 * p0
    d2 = p0 * w21 - p1 * w20
    return d1 > 1e-9 * w1_len * p_len and d2 > 1e-9 * p_len * w2_len


@njit(cache=True, nogil=True)
def _coplanar_shared_vertex_wedges_overlap(
    ua1_0: float,
    ua1_1: float,
    ua2_0: float,
    ua2_1: float,
    ub1_0: float,
    ub1_1: float,
    ub2_0: float,
    ub2_1: float,
) -> bool:
    """Return True if two 2D angular wedges from the origin overlap with positive area."""
    if ua1_0 * ua2_1 - ua1_1 * ua2_0 < 0.0:
        ua1_0, ua2_0 = ua2_0, ua1_0
        ua1_1, ua2_1 = ua2_1, ua1_1
    if ub1_0 * ub2_1 - ub1_1 * ub2_0 < 0.0:
        ub1_0, ub2_0 = ub2_0, ub1_0
        ub1_1, ub2_1 = ub2_1, ub1_1

    la1 = math.sqrt(ua1_0 * ua1_0 + ua1_1 * ua1_1)
    la2 = math.sqrt(ua2_0 * ua2_0 + ua2_1 * ua2_1)
    lb1 = math.sqrt(ub1_0 * ub1_0 + ub1_1 * ub1_1)
    lb2 = math.sqrt(ub2_0 * ub2_0 + ub2_1 * ub2_1)
    if la1 <= 1e-12 or la2 <= 1e-12 or lb1 <= 1e-12 or lb2 <= 1e-12:
        return False
    if abs(ua1_0 * ua2_1 - ua1_1 * ua2_0) <= 1e-12 * la1 * la2:
        return False
    if abs(ub1_0 * ub2_1 - ub1_1 * ub2_0) <= 1e-12 * lb1 * lb2:
        return False

    if (
        _ray_strictly_inside_wedge_2d(ua1_0, ua1_1, la1, ub1_0, ub1_1, lb1, ub2_0, ub2_1, lb2)
        or _ray_strictly_inside_wedge_2d(ua2_0, ua2_1, la2, ub1_0, ub1_1, lb1, ub2_0, ub2_1, lb2)
        or _ray_strictly_inside_wedge_2d(ub1_0, ub1_1, lb1, ua1_0, ua1_1, la1, ua2_0, ua2_1, la2)
        or _ray_strictly_inside_wedge_2d(ub2_0, ub2_1, lb2, ua1_0, ua1_1, la1, ua2_0, ua2_1, la2)
    ):
        return True

    # Identical CCW wedges on the same side overlap across their full shared angle.
    same_start = (
        abs(ua1_0 * ub1_1 - ua1_1 * ub1_0) <= 1e-9 * la1 * lb1
        and (ua1_0 * ub1_0 + ua1_1 * ub1_1) > 0.0
    )
    same_end = (
        abs(ua2_0 * ub2_1 - ua2_1 * ub2_0) <= 1e-9 * la2 * lb2
        and (ua2_0 * ub2_0 + ua2_1 * ub2_1) > 0.0
    )
    return same_start and same_end


@njit(cache=True, nogil=True)
def _shared_triangles_intersect(
    vertices: np.ndarray,
    f0: int,
    f1: int,
    f2: int,
    g0: int,
    g1: int,
    g2: int,
) -> bool:
    """Check intersection between triangles sharing 1 vertex or 1 edge without false positives."""
    a0_s = f0 == g0 or f0 == g1 or f0 == g2
    a1_s = f1 == g0 or f1 == g1 or f1 == g2
    a2_s = f2 == g0 or f2 == g1 or f2 == g2
    shared_count = int(a0_s) + int(a1_s) + int(a2_s)
    if shared_count == 3:
        return False  # Duplicate face handled separately.
    if shared_count == 2:
        if not a0_s:
            p, u, v = f0, f1, f2
        elif not a1_s:
            p, u, v = f1, f2, f0
        else:
            p, u, v = f2, f0, f1
        if g0 != u and g0 != v:
            q = g0
        elif g1 != u and g1 != v:
            q = g1
        else:
            q = g2
        ex = vertices[v, 0] - vertices[u, 0]
        ey = vertices[v, 1] - vertices[u, 1]
        ez = vertices[v, 2] - vertices[u, 2]
        px = vertices[p, 0] - vertices[u, 0]
        py = vertices[p, 1] - vertices[u, 1]
        pz = vertices[p, 2] - vertices[u, 2]
        qx = vertices[q, 0] - vertices[u, 0]
        qy = vertices[q, 1] - vertices[u, 1]
        qz = vertices[q, 2] - vertices[u, 2]
        nax = ey * pz - ez * py
        nay = ez * px - ex * pz
        naz = ex * py - ey * px
        nbx = ey * qz - ez * qy
        nby = ez * qx - ex * qz
        nbz = ex * qy - ey * qx
        la2 = nax * nax + nay * nay + naz * naz
        lb2 = nbx * nbx + nby * nby + nbz * nbz
        if la2 <= 1e-24 or lb2 <= 1e-24:
            return False
        dot_nn = nax * nbx + nay * nby + naz * nbz
        return dot_nn > (1.0 - 1e-6) * math.sqrt(la2 * lb2)

    if a0_s:
        su, a1, a2 = f0, f1, f2
    elif a1_s:
        su, a1, a2 = f1, f2, f0
    else:
        su, a1, a2 = f2, f0, f1
    if g0 == su:
        b1, b2 = g1, g2
    elif g1 == su:
        b1, b2 = g2, g0
    else:
        b1, b2 = g0, g1
    ua1x = vertices[a1, 0] - vertices[su, 0]
    ua1y = vertices[a1, 1] - vertices[su, 1]
    ua1z = vertices[a1, 2] - vertices[su, 2]
    ua2x = vertices[a2, 0] - vertices[su, 0]
    ua2y = vertices[a2, 1] - vertices[su, 1]
    ua2z = vertices[a2, 2] - vertices[su, 2]
    ub1x = vertices[b1, 0] - vertices[su, 0]
    ub1y = vertices[b1, 1] - vertices[su, 1]
    ub1z = vertices[b1, 2] - vertices[su, 2]
    ub2x = vertices[b2, 0] - vertices[su, 0]
    ub2y = vertices[b2, 1] - vertices[su, 1]
    ub2z = vertices[b2, 2] - vertices[su, 2]
    nax, nay, naz = _cross3(ua1x, ua1y, ua1z, ua2x, ua2y, ua2z)
    nbx, nby, nbz = _cross3(ub1x, ub1y, ub1z, ub2x, ub2y, ub2z)
    la2 = nax * nax + nay * nay + naz * naz
    lb2 = nbx * nbx + nby * nby + nbz * nbz
    if la2 > 1e-24 and lb2 > 1e-24:
        la = math.sqrt(la2)
        lb = math.sqrt(lb2)
        dot_nn = nax * nbx + nay * nby + naz * nbz
        plane_tol = 1e-9
        # Require both planes to be parallel AND all non-shared vertices to lie
        # on the other triangle's plane (matching _triangles_intersect's 1e-9 tol).
        if (
            abs(dot_nn) >= (1.0 - 1e-6) * la * lb
            and abs(ub1x * nax + ub1y * nay + ub1z * naz) <= plane_tol * la
            and abs(ub2x * nax + ub2y * nay + ub2z * naz) <= plane_tol * la
            and abs(ua1x * nbx + ua1y * nby + ua1z * nbz) <= plane_tol * lb
            and abs(ua2x * nbx + ua2y * nby + ua2z * nbz) <= plane_tol * lb
        ):
            ax = abs(nax)
            ay = abs(nay)
            az = abs(naz)
            if ax >= ay and ax >= az:
                return _coplanar_shared_vertex_wedges_overlap(
                    ua1y, ua1z, ua2y, ua2z, ub1y, ub1z, ub2y, ub2z
                )
            if ay >= az:
                return _coplanar_shared_vertex_wedges_overlap(
                    ua1x, ua1z, ua2x, ua2z, ub1x, ub1z, ub2x, ub2z
                )
            return _coplanar_shared_vertex_wedges_overlap(
                ua1x, ua1y, ua2x, ua2y, ub1x, ub1y, ub2x, ub2y
            )
    return _segment_pierces_triangle_interior(
        vertices[a1, 0],
        vertices[a1, 1],
        vertices[a1, 2],
        vertices[a2, 0],
        vertices[a2, 1],
        vertices[a2, 2],
        vertices[su, 0],
        vertices[su, 1],
        vertices[su, 2],
        vertices[b1, 0],
        vertices[b1, 1],
        vertices[b1, 2],
        vertices[b2, 0],
        vertices[b2, 1],
        vertices[b2, 2],
    ) or _segment_pierces_triangle_interior(
        vertices[b1, 0],
        vertices[b1, 1],
        vertices[b1, 2],
        vertices[b2, 0],
        vertices[b2, 1],
        vertices[b2, 2],
        vertices[su, 0],
        vertices[su, 1],
        vertices[su, 2],
        vertices[a1, 0],
        vertices[a1, 1],
        vertices[a1, 2],
        vertices[a2, 0],
        vertices[a2, 1],
        vertices[a2, 2],
    )


@njit(cache=True, nogil=True)
def _record_sample(
    sample_a: np.ndarray,
    sample_b: np.ndarray,
    sample_len: int,
    max_samples: int,
    worst_idx: int,
    fa: int,
    fb: int,
) -> tuple[int, int]:
    """Maintain the lexicographically smallest max_samples canonical pairs."""
    if max_samples <= 0:
        return 0, 0
    if sample_len < max_samples:
        sample_a[sample_len] = fa
        sample_b[sample_len] = fb
        if sample_len == 0:
            worst_idx = 0
        else:
            wa = sample_a[worst_idx]
            wb = sample_b[worst_idx]
            if fa > wa or (fa == wa and fb > wb):
                worst_idx = sample_len
        return sample_len + 1, worst_idx
    wa = sample_a[worst_idx]
    wb = sample_b[worst_idx]
    if fa < wa or (fa == wa and fb < wb):
        sample_a[worst_idx] = fa
        sample_b[worst_idx] = fb
        new_worst = 0
        na = sample_a[0]
        nb = sample_b[0]
        for k in range(1, max_samples):
            ka = sample_a[k]
            kb = sample_b[k]
            if ka > na or (ka == na and kb > nb):
                new_worst = k
                na = ka
                nb = kb
        return max_samples, new_worst
    return max_samples, worst_idx


@njit(cache=True, nogil=True)
def _test_pair(
    vertices: np.ndarray,
    f0: int,
    f1: int,
    f2: int,
    g0: int,
    g1: int,
    g2: int,
    ta: np.ndarray,
    tb: np.ndarray,
    loaded_a: bool,
) -> tuple[bool, bool]:
    if (
        g0 == f0
        or g0 == f1
        or g0 == f2
        or g1 == f0
        or g1 == f1
        or g1 == f2
        or g2 == f0
        or g2 == f1
        or g2 == f2
    ):
        return _shared_triangles_intersect(vertices, f0, f1, f2, g0, g1, g2), loaded_a
    if not loaded_a:
        _load_triangle(vertices, f0, f1, f2, ta)
        loaded_a = True
    _load_triangle(vertices, g0, g1, g2, tb)
    return _triangles_intersect(ta, tb), loaded_a


@njit(cache=True, nogil=True)
def _is_canonical_cell_owner(
    key: np.uint64,
    lo_cells: np.ndarray,
    hi_cells: np.ndarray,
    ci_a: int,
    ci_b: int,
    use_bitpack: bool,
) -> bool:
    ox = lo_cells[ci_a, 0] if lo_cells[ci_a, 0] >= lo_cells[ci_b, 0] else lo_cells[ci_b, 0]
    oy = lo_cells[ci_a, 1] if lo_cells[ci_a, 1] >= lo_cells[ci_b, 1] else lo_cells[ci_b, 1]
    oz = lo_cells[ci_a, 2] if lo_cells[ci_a, 2] >= lo_cells[ci_b, 2] else lo_cells[ci_b, 2]
    mx = hi_cells[ci_a, 0] if hi_cells[ci_a, 0] <= hi_cells[ci_b, 0] else hi_cells[ci_b, 0]
    my = hi_cells[ci_a, 1] if hi_cells[ci_a, 1] <= hi_cells[ci_b, 1] else hi_cells[ci_b, 1]
    mz = hi_cells[ci_a, 2] if hi_cells[ci_a, 2] <= hi_cells[ci_b, 2] else hi_cells[ci_b, 2]
    if ox > mx or oy > my or oz > mz:
        return False
    return _cell_key(ox, oy, oz, use_bitpack) == key


@njit(cache=True, nogil=True)
def _scan_sorted_cell_pairs(
    cell_keys: np.ndarray,
    normal_pos: np.ndarray,
    normal_local: np.ndarray,
    lo_cells: np.ndarray,
    hi_cells: np.ndarray,
    use_bitpack: bool,
    valid_ids: np.ndarray,
    faces: np.ndarray,
    vertices: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    start_idx: int,
    stop_idx: int,
    collect_all: bool,
    max_samples: int,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Test triangle pairs inside contiguous equal-cell runs with single-cell ownership."""
    eps = 1e-12
    cap = 1024 if collect_all else max(1, max_samples)
    out_a = np.empty(cap, dtype=np.int64)
    out_b = np.empty(cap, dtype=np.int64)
    ta = np.empty((3, 3), dtype=np.float64)
    tb = np.empty((3, 3), dtype=np.float64)
    count = 0
    tested = 0
    sample_len = 0
    worst_idx = 0

    run_start = start_idx
    while run_start < stop_idx:
        key = cell_keys[run_start]
        run_end = run_start + 1
        while run_end < stop_idx and cell_keys[run_end] == key:
            run_end += 1
        if run_end - run_start >= 2:
            for i in range(run_start, run_end - 1):
                ci_a = normal_pos[i]
                la = normal_local[ci_a]
                fa = valid_ids[la]
                min_a0, min_a1, min_a2 = bmin[la, 0], bmin[la, 1], bmin[la, 2]
                max_a0, max_a1, max_a2 = bmax[la, 0], bmax[la, 1], bmax[la, 2]
                f0, f1, f2 = faces[fa, 0], faces[fa, 1], faces[fa, 2]
                loaded_a = False
                for j in range(i + 1, run_end):
                    ci_b = normal_pos[j]
                    if ci_a == ci_b:
                        continue
                    if not _is_canonical_cell_owner(
                        key, lo_cells, hi_cells, ci_a, ci_b, use_bitpack
                    ):
                        continue
                    lb = normal_local[ci_b]
                    if (
                        max_a0 < bmin[lb, 0] - eps
                        or bmax[lb, 0] < min_a0 - eps
                        or max_a1 < bmin[lb, 1] - eps
                        or bmax[lb, 1] < min_a1 - eps
                        or max_a2 < bmin[lb, 2] - eps
                        or bmax[lb, 2] < min_a2 - eps
                    ):
                        continue
                    fb = valid_ids[lb]
                    g0, g1, g2 = faces[fb, 0], faces[fb, 1], faces[fb, 2]
                    tested += 1
                    hit, loaded_a = _test_pair(vertices, f0, f1, f2, g0, g1, g2, ta, tb, loaded_a)
                    if hit:
                        if fa < fb:
                            pa_i, pb_i = fa, fb
                        else:
                            pa_i, pb_i = fb, fa
                        if collect_all:
                            if count == cap:
                                new_cap = cap * 2
                                new_a = np.empty(new_cap, dtype=np.int64)
                                new_b = np.empty(new_cap, dtype=np.int64)
                                new_a[:count] = out_a
                                new_b[:count] = out_b
                                out_a = new_a
                                out_b = new_b
                                cap = new_cap
                            out_a[count] = pa_i
                            out_b[count] = pb_i
                        else:
                            sample_len, worst_idx = _record_sample(
                                out_a, out_b, sample_len, max_samples, worst_idx, pa_i, pb_i
                            )
                        count += 1
        run_start = run_end
    if collect_all:
        return count, tested, out_a[:count], out_b[:count]
    return count, tested, out_a[:sample_len], out_b[:sample_len]


@njit(cache=True, nogil=True)
def _scan_dense_run_block(
    key: np.uint64,
    run_pos: np.ndarray,
    run_bmin_axis: np.ndarray,
    normal_local: np.ndarray,
    lo_cells: np.ndarray,
    hi_cells: np.ndarray,
    use_bitpack: bool,
    valid_ids: np.ndarray,
    faces: np.ndarray,
    vertices: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    sweep_axis: int,
    i_start: int,
    i_stop: int,
    collect_all: bool,
    max_samples: int,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Scan a block of a single sorted dense cell run with axis sweep early exit."""
    eps = 1e-12
    n_run = len(run_pos)
    cap = 1024 if collect_all else max(1, max_samples)
    out_a = np.empty(cap, dtype=np.int64)
    out_b = np.empty(cap, dtype=np.int64)
    ta = np.empty((3, 3), dtype=np.float64)
    tb = np.empty((3, 3), dtype=np.float64)
    count = 0
    tested = 0
    sample_len = 0
    worst_idx = 0

    for i in range(i_start, i_stop):
        ci_a = run_pos[i]
        la = normal_local[ci_a]
        fa = valid_ids[la]
        min_a0, min_a1, min_a2 = bmin[la, 0], bmin[la, 1], bmin[la, 2]
        max_a0, max_a1, max_a2 = bmax[la, 0], bmax[la, 1], bmax[la, 2]
        limit = bmax[la, sweep_axis] + eps
        f0, f1, f2 = faces[fa, 0], faces[fa, 1], faces[fa, 2]
        loaded_a = False
        for j in range(i + 1, n_run):
            if run_bmin_axis[j] > limit:
                break
            ci_b = run_pos[j]
            if ci_a == ci_b:
                continue
            if not _is_canonical_cell_owner(key, lo_cells, hi_cells, ci_a, ci_b, use_bitpack):
                continue
            lb = normal_local[ci_b]
            if (
                max_a0 < bmin[lb, 0] - eps
                or bmax[lb, 0] < min_a0 - eps
                or max_a1 < bmin[lb, 1] - eps
                or bmax[lb, 1] < min_a1 - eps
                or max_a2 < bmin[lb, 2] - eps
                or bmax[lb, 2] < min_a2 - eps
            ):
                continue
            fb = valid_ids[lb]
            g0, g1, g2 = faces[fb, 0], faces[fb, 1], faces[fb, 2]
            tested += 1
            hit, loaded_a = _test_pair(vertices, f0, f1, f2, g0, g1, g2, ta, tb, loaded_a)
            if hit:
                if fa < fb:
                    pa_i, pb_i = fa, fb
                else:
                    pa_i, pb_i = fb, fa
                if collect_all:
                    if count == cap:
                        new_cap = cap * 2
                        new_a = np.empty(new_cap, dtype=np.int64)
                        new_b = np.empty(new_cap, dtype=np.int64)
                        new_a[:count] = out_a
                        new_b[:count] = out_b
                        out_a = new_a
                        out_b = new_b
                        cap = new_cap
                    out_a[count] = pa_i
                    out_b[count] = pb_i
                else:
                    sample_len, worst_idx = _record_sample(
                        out_a, out_b, sample_len, max_samples, worst_idx, pa_i, pb_i
                    )
                count += 1
    if collect_all:
        return count, tested, out_a[:count], out_b[:count]
    return count, tested, out_a[:sample_len], out_b[:sample_len]


@njit(cache=True, nogil=True)
def _lower_bound(arr: np.ndarray, target: float) -> int:
    lo = 0
    hi = len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, nogil=True)
def _upper_bound(arr: np.ndarray, target: float) -> int:
    lo = 0
    hi = len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, nogil=True)
def _scan_large_vs_normal_pairs(
    large_local: np.ndarray,
    normal_sorted: np.ndarray,
    normal_bmin_axis: np.ndarray,
    axis: int,
    large_threshold: float,
    valid_ids: np.ndarray,
    faces: np.ndarray,
    vertices: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    collect_all: bool,
    max_samples: int,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Test oversized faces against normal-sized faces via exact axis sweep-and-prune."""
    eps = 1e-12
    cap = 256 if collect_all else max(1, max_samples)
    out_a = np.empty(cap, dtype=np.int64)
    out_b = np.empty(cap, dtype=np.int64)
    ta = np.empty((3, 3), dtype=np.float64)
    tb = np.empty((3, 3), dtype=np.float64)
    count = 0
    tested = 0
    sample_len = 0
    worst_idx = 0

    for idx in range(len(large_local)):
        la = large_local[idx]
        fa = valid_ids[la]
        min_a0, min_a1, min_a2 = bmin[la, 0], bmin[la, 1], bmin[la, 2]
        max_a0, max_a1, max_a2 = bmax[la, 0], bmax[la, 1], bmax[la, 2]
        f0, f1, f2 = faces[fa, 0], faces[fa, 1], faces[fa, 2]
        loaded_a = False

        lo = _lower_bound(normal_bmin_axis, bmin[la, axis] - large_threshold - eps)
        hi = _upper_bound(normal_bmin_axis, bmax[la, axis] + eps)
        for k in range(lo, hi):
            lb = normal_sorted[k]
            if (
                max_a0 < bmin[lb, 0] - eps
                or bmax[lb, 0] < min_a0 - eps
                or max_a1 < bmin[lb, 1] - eps
                or bmax[lb, 1] < min_a1 - eps
                or max_a2 < bmin[lb, 2] - eps
                or bmax[lb, 2] < min_a2 - eps
            ):
                continue
            fb = valid_ids[lb]
            g0, g1, g2 = faces[fb, 0], faces[fb, 1], faces[fb, 2]
            tested += 1
            hit, loaded_a = _test_pair(vertices, f0, f1, f2, g0, g1, g2, ta, tb, loaded_a)
            if hit:
                if fa < fb:
                    pa_i, pb_i = fa, fb
                else:
                    pa_i, pb_i = fb, fa
                if collect_all:
                    if count == cap:
                        new_cap = cap * 2
                        new_a = np.empty(new_cap, dtype=np.int64)
                        new_b = np.empty(new_cap, dtype=np.int64)
                        new_a[:count] = out_a
                        new_b[:count] = out_b
                        out_a = new_a
                        out_b = new_b
                        cap = new_cap
                    out_a[count] = pa_i
                    out_b[count] = pb_i
                else:
                    sample_len, worst_idx = _record_sample(
                        out_a, out_b, sample_len, max_samples, worst_idx, pa_i, pb_i
                    )
                count += 1
    if collect_all:
        return count, tested, out_a[:count], out_b[:count]
    return count, tested, out_a[:sample_len], out_b[:sample_len]


@njit(cache=True, nogil=True)
def _scan_large_vs_large_pairs(
    large_sorted: np.ndarray,
    large_bmin_axis: np.ndarray,
    axis: int,
    valid_ids: np.ndarray,
    faces: np.ndarray,
    vertices: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    start_idx: int,
    stop_idx: int,
    collect_all: bool,
    max_samples: int,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Test oversized face pairs via exact sorted-axis sweep-and-prune."""
    eps = 1e-12
    n_large = len(large_sorted)
    cap = 256 if collect_all else max(1, max_samples)
    out_a = np.empty(cap, dtype=np.int64)
    out_b = np.empty(cap, dtype=np.int64)
    ta = np.empty((3, 3), dtype=np.float64)
    tb = np.empty((3, 3), dtype=np.float64)
    count = 0
    tested = 0
    sample_len = 0
    worst_idx = 0

    for i in range(start_idx, stop_idx):
        la = large_sorted[i]
        fa = valid_ids[la]
        min_a0, min_a1, min_a2 = bmin[la, 0], bmin[la, 1], bmin[la, 2]
        max_a0, max_a1, max_a2 = bmax[la, 0], bmax[la, 1], bmax[la, 2]
        limit = bmax[la, axis] + eps
        f0, f1, f2 = faces[fa, 0], faces[fa, 1], faces[fa, 2]
        loaded_a = False
        for j in range(i + 1, n_large):
            if large_bmin_axis[j] > limit:
                break
            lb = large_sorted[j]
            if (
                max_a0 < bmin[lb, 0] - eps
                or bmax[lb, 0] < min_a0 - eps
                or max_a1 < bmin[lb, 1] - eps
                or bmax[lb, 1] < min_a1 - eps
                or max_a2 < bmin[lb, 2] - eps
                or bmax[lb, 2] < min_a2 - eps
            ):
                continue
            fb = valid_ids[lb]
            g0, g1, g2 = faces[fb, 0], faces[fb, 1], faces[fb, 2]
            tested += 1
            hit, loaded_a = _test_pair(vertices, f0, f1, f2, g0, g1, g2, ta, tb, loaded_a)
            if hit:
                if fa < fb:
                    pa_i, pb_i = fa, fb
                else:
                    pa_i, pb_i = fb, fa
                if collect_all:
                    if count == cap:
                        new_cap = cap * 2
                        new_a = np.empty(new_cap, dtype=np.int64)
                        new_b = np.empty(new_cap, dtype=np.int64)
                        new_a[:count] = out_a
                        new_b[:count] = out_b
                        out_a = new_a
                        out_b = new_b
                        cap = new_cap
                    out_a[count] = pa_i
                    out_b[count] = pb_i
                else:
                    sample_len, worst_idx = _record_sample(
                        out_a, out_b, sample_len, max_samples, worst_idx, pa_i, pb_i
                    )
                count += 1
    if collect_all:
        return count, tested, out_a[:count], out_b[:count]
    return count, tested, out_a[:sample_len], out_b[:sample_len]


def _merge_samples(
    samples: list[tuple[int, int]],
    pa: np.ndarray,
    pb: np.ndarray,
    max_samples: int,
) -> None:
    if max_samples <= 0 or len(pa) == 0:
        return
    samples.extend(zip(pa.tolist(), pb.tolist(), strict=True))
    if len(samples) > max_samples:
        samples.sort()
        del samples[max_samples:]


def _detect_self_intersections_impl(
    vertices: np.ndarray,
    faces: np.ndarray,
    valid_face_mask: np.ndarray,
    *,
    voxel_size: float,
    chunk_face_budget: int,
    collect_all: bool,
    max_samples: int,
    workers_override: int | None = None,
    stats: dict[str, Any] | None = None,
) -> tuple[int, list[tuple[int, int]]]:
    """Detect triangle self-intersections with canonical cell ownership and bounded work."""
    valid_ids = np.flatnonzero(valid_face_mask)
    n_valid = len(valid_ids)
    if n_valid < 2:
        if stats is not None:
            stats["tested_pairs"] = 0
            stats["dense_runs"] = 0
            stats["normal_entries"] = 0
        return 0, []

    verts_c = np.ascontiguousarray(vertices, dtype=np.float64)
    faces_c = np.ascontiguousarray(faces)
    bmin = np.empty((n_valid, 3), dtype=np.float64)
    bmax = np.empty((n_valid, 3), dtype=np.float64)
    for start in range(0, n_valid, _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, n_valid)
        tri_b = verts_c[faces_c[valid_ids[start:stop]]]
        bmin[start:stop] = tri_b.min(axis=1)
        bmax[start:stop] = tri_b.max(axis=1)
    max_dims = (bmax - bmin).max(axis=1)
    p90 = float(np.percentile(max_dims, 90)) if n_valid > 10 else float(np.max(max_dims))
    cell_size = max(float(voxel_size) * 2.0, p90 * 1.5, 1e-6)

    large_threshold = 2.0 * cell_size
    is_large = max_dims > large_threshold
    del max_dims
    normal_local = np.ascontiguousarray(np.flatnonzero(~is_large), dtype=np.int64)
    large_local = np.ascontiguousarray(np.flatnonzero(is_large), dtype=np.int64)
    del is_large

    budget = max(1, int(chunk_face_budget))
    eps = 1e-12
    workers = (
        max(1, int(workers_override))
        if workers_override is not None
        else _default_validation_workers()
    )
    total_count = 0
    total_tested = 0
    dense_run_count = 0
    normal_entry_count = 0
    collected: list[tuple[int, int]] = []
    samples: list[tuple[int, int]] = []

    def _consume(task_count: int, task_tested: int, pa: np.ndarray, pb: np.ndarray) -> None:
        nonlocal total_count, total_tested
        total_count += int(task_count)
        total_tested += int(task_tested)
        if collect_all:
            if len(pa):
                collected.extend(zip(pa.tolist(), pb.tolist(), strict=True))
        else:
            _merge_samples(samples, pa, pb, max_samples)

    # 1. Normal faces via canonical cell ownership, sorted spatial keys, and dense-run sweeping.
    if len(normal_local) >= 2 and n_valid <= np.iinfo(np.int32).max:
        origin = bmin[normal_local].min(axis=0)
        inv_cell = 1.0 / cell_size
        lo_raw = np.maximum(
            0, np.floor((bmin[normal_local] - eps - origin) * inv_cell).astype(np.int64)
        )
        hi_raw = np.maximum(
            lo_raw, np.floor((bmax[normal_local] + eps - origin) * inv_cell).astype(np.int64)
        )
        use_bitpack = bool(int(hi_raw.max()) <= 0x1FFFFF)
        cell_dtype = np.int32 if int(hi_raw.max()) <= np.iinfo(np.int32).max else np.int64
        lo_cells = np.ascontiguousarray(lo_raw, dtype=cell_dtype)
        hi_cells = np.ascontiguousarray(hi_raw, dtype=cell_dtype)
        del lo_raw, hi_raw
        cell_keys, normal_pos = _pack_cell_entries(lo_cells, hi_cells, use_bitpack)
        if use_bitpack:
            order = np.argsort(cell_keys, kind="quicksort")
            cell_keys = np.ascontiguousarray(cell_keys[order])
            normal_pos = np.ascontiguousarray(normal_pos[order])
            del order
        else:
            # Break ties by face index and drop duplicate (hash_key, face) entries so
            # hash collisions never visit the same pair twice in one bucket.
            order = np.lexsort((normal_pos, cell_keys))
            cell_keys = np.ascontiguousarray(cell_keys[order])
            normal_pos = np.ascontiguousarray(normal_pos[order])
            del order
            if len(cell_keys) > 1:
                unique_mask = np.empty(len(cell_keys), dtype=bool)
                unique_mask[0] = True
                unique_mask[1:] = (cell_keys[1:] != cell_keys[:-1]) | (
                    normal_pos[1:] != normal_pos[:-1]
                )
                cell_keys = np.ascontiguousarray(cell_keys[unique_mask])
                normal_pos = np.ascontiguousarray(normal_pos[unique_mask])
                del unique_mask

        total_entries = len(cell_keys)
        normal_entry_count = int(total_entries)
        # Partition contiguous cell runs into small-run batches and dense-run sweep blocks.
        small_chunks: list[tuple[int, int]] = []
        dense_tasks: list[tuple[np.uint64, np.ndarray, np.ndarray, int, int, int]] = []
        if total_entries > 1:
            change = np.flatnonzero(cell_keys[1:] != cell_keys[:-1]) + 1
            starts = np.empty(len(change) + 1, dtype=np.int64)
            starts[0] = 0
            starts[1:] = change
            ends = np.empty(len(change) + 1, dtype=np.int64)
            ends[:-1] = change
            ends[-1] = total_entries
            batch_start: int | None = None
            batch_end = 0
            for rs_i, re_i in zip(starts.tolist(), ends.tolist(), strict=True):
                run_len = re_i - rs_i
                if run_len < 2:
                    continue
                if run_len < _DENSE_RUN_THRESHOLD:
                    if batch_start is None:
                        batch_start = rs_i
                        batch_end = re_i
                    elif re_i - batch_start <= budget:
                        batch_end = re_i
                    else:
                        small_chunks.append((batch_start, batch_end))
                        batch_start = rs_i
                        batch_end = re_i
                else:
                    if batch_start is not None:
                        small_chunks.append((batch_start, batch_end))
                        batch_start = None
                    dense_run_count += 1
                    run_pos = normal_pos[rs_i:re_i]
                    run_local = normal_local[run_pos]
                    run_span = bmax[run_local].max(axis=0) - bmin[run_local].min(axis=0)
                    sweep_axis = int(np.argmax(run_span))
                    run_bmin_raw = bmin[run_local, sweep_axis]
                    run_order = np.argsort(run_bmin_raw, kind="quicksort")
                    sorted_run_pos = np.ascontiguousarray(run_pos[run_order], dtype=np.int32)
                    sorted_run_bmin = np.ascontiguousarray(
                        run_bmin_raw[run_order], dtype=np.float64
                    )
                    del run_order, run_bmin_raw, run_local
                    run_key = cell_keys[rs_i]
                    block_size = max(1, min(budget, max(64, run_len // max(1, workers * 4))))
                    for i_start in range(0, run_len - 1, block_size):
                        i_stop = min(i_start + block_size, run_len - 1)
                        dense_tasks.append(
                            (run_key, sorted_run_pos, sorted_run_bmin, sweep_axis, i_start, i_stop)
                        )
            if batch_start is not None:
                small_chunks.append((batch_start, batch_end))

        n_normal_tasks = len(small_chunks) + len(dense_tasks)
        if workers > 1 and n_normal_tasks > 1:
            with ThreadPoolExecutor(max_workers=min(workers, n_normal_tasks)) as executor:
                futures = [
                    executor.submit(
                        _scan_sorted_cell_pairs,
                        cell_keys,
                        normal_pos,
                        normal_local,
                        lo_cells,
                        hi_cells,
                        use_bitpack,
                        valid_ids,
                        faces_c,
                        verts_c,
                        bmin,
                        bmax,
                        s,
                        e,
                        collect_all,
                        max_samples,
                    )
                    for s, e in small_chunks
                ]
                for (
                    run_key,
                    sorted_run_pos,
                    sorted_run_bmin,
                    sweep_axis,
                    i_start,
                    i_stop,
                ) in dense_tasks:
                    futures.append(
                        executor.submit(
                            _scan_dense_run_block,
                            run_key,
                            sorted_run_pos,
                            sorted_run_bmin,
                            normal_local,
                            lo_cells,
                            hi_cells,
                            use_bitpack,
                            valid_ids,
                            faces_c,
                            verts_c,
                            bmin,
                            bmax,
                            sweep_axis,
                            i_start,
                            i_stop,
                            collect_all,
                            max_samples,
                        )
                    )
                for fut in futures:
                    _consume(*fut.result())
        else:
            for s, e in small_chunks:
                _consume(
                    *_scan_sorted_cell_pairs(
                        cell_keys,
                        normal_pos,
                        normal_local,
                        lo_cells,
                        hi_cells,
                        use_bitpack,
                        valid_ids,
                        faces_c,
                        verts_c,
                        bmin,
                        bmax,
                        s,
                        e,
                        collect_all,
                        max_samples,
                    )
                )
            for (
                run_key,
                sorted_run_pos,
                sorted_run_bmin,
                sweep_axis,
                i_start,
                i_stop,
            ) in dense_tasks:
                _consume(
                    *_scan_dense_run_block(
                        run_key,
                        sorted_run_pos,
                        sorted_run_bmin,
                        normal_local,
                        lo_cells,
                        hi_cells,
                        use_bitpack,
                        valid_ids,
                        faces_c,
                        verts_c,
                        bmin,
                        bmax,
                        sweep_axis,
                        i_start,
                        i_stop,
                        collect_all,
                        max_samples,
                    )
                )
        del cell_keys, normal_pos, lo_cells, hi_cells, dense_tasks

    # 2. Oversized faces via exact sorted-axis sweep-and-prune across balanced workers.
    if len(large_local):
        scene_span = bmax.max(axis=0) - bmin.min(axis=0)
        axis = int(np.argmax(scene_span))
        chunk_size = max(1, min(budget, (len(large_local) + workers - 1) // workers))

        if len(normal_local):
            norm_order = np.argsort(bmin[normal_local, axis], kind="quicksort")
            normal_sorted = np.ascontiguousarray(normal_local[norm_order], dtype=np.int64)
            normal_bmin_axis = np.ascontiguousarray(bmin[normal_sorted, axis], dtype=np.float64)
            del norm_order
            large_chunks = [
                (s, min(s + chunk_size, len(large_local)))
                for s in range(0, len(large_local), chunk_size)
            ]
            if workers > 1 and len(large_chunks) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(large_chunks))) as executor:
                    futures = [
                        executor.submit(
                            _scan_large_vs_normal_pairs,
                            large_local[s:e],
                            normal_sorted,
                            normal_bmin_axis,
                            axis,
                            large_threshold,
                            valid_ids,
                            faces_c,
                            verts_c,
                            bmin,
                            bmax,
                            collect_all,
                            max_samples,
                        )
                        for s, e in large_chunks
                    ]
                    for fut in futures:
                        _consume(*fut.result())
            else:
                for s, e in large_chunks:
                    _consume(
                        *_scan_large_vs_normal_pairs(
                            large_local[s:e],
                            normal_sorted,
                            normal_bmin_axis,
                            axis,
                            large_threshold,
                            valid_ids,
                            faces_c,
                            verts_c,
                            bmin,
                            bmax,
                            collect_all,
                            max_samples,
                        )
                    )
            del normal_sorted, normal_bmin_axis

        if len(large_local) >= 2:
            large_order = np.argsort(bmin[large_local, axis], kind="quicksort")
            large_sorted = np.ascontiguousarray(large_local[large_order], dtype=np.int64)
            large_bmin_axis = np.ascontiguousarray(bmin[large_sorted, axis], dtype=np.float64)
            del large_order
            pair_chunks = [
                (s, min(s + chunk_size, len(large_sorted)))
                for s in range(0, len(large_sorted), chunk_size)
            ]
            if workers > 1 and len(pair_chunks) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(pair_chunks))) as executor:
                    futures = [
                        executor.submit(
                            _scan_large_vs_large_pairs,
                            large_sorted,
                            large_bmin_axis,
                            axis,
                            valid_ids,
                            faces_c,
                            verts_c,
                            bmin,
                            bmax,
                            s,
                            e,
                            collect_all,
                            max_samples,
                        )
                        for s, e in pair_chunks
                    ]
                    for fut in futures:
                        _consume(*fut.result())
            else:
                for s, e in pair_chunks:
                    _consume(
                        *_scan_large_vs_large_pairs(
                            large_sorted,
                            large_bmin_axis,
                            axis,
                            valid_ids,
                            faces_c,
                            verts_c,
                            bmin,
                            bmax,
                            s,
                            e,
                            collect_all,
                            max_samples,
                        )
                    )
            del large_sorted, large_bmin_axis

    del bmin, bmax, normal_local, large_local
    if n_valid >= _FACE_BATCH_SIZE:
        from ..mesh_simplification import _trim_free_heap_pages

        gc.collect()
        _trim_free_heap_pages()
    if stats is not None:
        stats["tested_pairs"] = int(total_tested)
        stats["dense_runs"] = int(dense_run_count)
        stats["normal_entries"] = int(normal_entry_count)
    if collect_all:
        unique_sorted = sorted(set(collected))
        return len(unique_sorted), unique_sorted
    samples.sort()
    return int(total_count), samples


def _detect_self_intersections_chunked(
    vertices: np.ndarray,
    faces: np.ndarray,
    valid_face_mask: np.ndarray,
    *,
    voxel_size: float,
    chunk_face_budget: int,
    workers_override: int | None = None,
    stats: dict[str, Any] | None = None,
) -> list[tuple[int, int]]:
    """Detect all unique triangle self-intersection pairs in sorted canonical order."""
    _, pairs = _detect_self_intersections_impl(
        vertices,
        faces,
        valid_face_mask,
        voxel_size=voxel_size,
        chunk_face_budget=chunk_face_budget,
        collect_all=True,
        max_samples=0,
        workers_override=workers_override,
        stats=stats,
    )
    return pairs


def _detect_self_intersections_summary(
    vertices: np.ndarray,
    faces: np.ndarray,
    valid_face_mask: np.ndarray,
    *,
    voxel_size: float,
    chunk_face_budget: int,
    max_sample_pairs: int,
    workers_override: int | None = None,
    stats: dict[str, Any] | None = None,
) -> tuple[int, list[tuple[int, int]]]:
    """Stream exact self-intersection count and lexicographically smallest sample pairs."""
    return _detect_self_intersections_impl(
        vertices,
        faces,
        valid_face_mask,
        voxel_size=voxel_size,
        chunk_face_budget=chunk_face_budget,
        collect_all=False,
        max_samples=max(0, int(max_sample_pairs)),
        workers_override=workers_override,
        stats=stats,
    )
